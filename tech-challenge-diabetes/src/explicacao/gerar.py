"""Gera a explicação de uma triagem.

Uso (a partir desta pasta do projeto):
    python -m src.explicacao.gerar --mostrar-prompt        # só mostra o que seria enviado
    python -m src.explicacao.gerar --llm llama --perfil limiar
    python -m src.explicacao.gerar --llm claude --indice 10 --prompt v3

Sem `--llm`, ou se a LLM falhar, o texto padrão é usado. Os pacientes vêm do
conjunto de validação; o de teste continua reservado para a comparação final.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.config import FEATURES, PASTA_RESULTADOS, RECALL_ALVO
from src.evaluate import pontos_de_operacao
from src.explicacao.adapters import ADAPTERS, ClienteLLM, ErroLLM, criar_cliente
from src.explicacao.entrada import EntradaExplicacao, Triagem
from src.explicacao.prompts import PROMPTS, montar_mensagens, pedir_correcao
from src.explicacao.saida import (AVISO, RespostaInvalida, SaidaExplicacao, explicacao_padrao,
                                  interpretar, verificar)
from src.genetico.modelos import construir_modelo
from src.logs import configurar_logs
from src.preprocessing import carregar_dados, preparar_dados, separar_conjuntos

# Nome fixo: com `python -m`, __name__ seria "__main__" e ficaria fora do logger do projeto
logger = logging.getLogger("src.explicacao.gerar")

EXPERIMENTO_PADRAO = PASTA_RESULTADOS / "experimentos" / "xgboost_equilibrado_s42.json"
PROMPT_PADRAO = "v2"
TENTATIVAS = 2


class Tentativa(BaseModel):
    """Uma resposta da LLM e o resultado da verificação."""
    texto: str
    problemas: list[str]        # vazio = aprovada
    segundos: float
    tokens_entrada: int | None = None
    tokens_saida: int | None = None


class Explicacao(BaseModel):
    """Explicação pronta para uso, com a origem do texto."""
    entrada: EntradaExplicacao
    conteudo: SaidaExplicacao
    aviso: str = AVISO
    origem: str                 # "llm" ou "padrao"
    prompt: str
    llm: str | None = None
    modelo_llm: str | None = None
    historico: list[Tentativa] = []
    erro: str | None = None     # falha de acesso à LLM
    segundos: float = 0.0


def explicar(entrada: EntradaExplicacao, cliente: ClienteLLM | None,
             prompt: str = PROMPT_PADRAO, tentativas: int = TENTATIVAS) -> Explicacao:
    """Consulta a LLM, verifica a resposta e recorre ao texto padrão se necessário."""
    inicio = time.perf_counter()
    mensagens = montar_mensagens(entrada, prompt)
    historico: list[Tentativa] = []
    conteudo, erro_acesso = None, None

    while cliente is not None and conteudo is None and len(historico) < tentativas:
        comeco = time.perf_counter()
        try:
            resposta = cliente.completar(mensagens)
        except ErroLLM as erro:
            erro_acesso = str(erro)
            break                       # o atraso não compensa: o texto padrão atende
        try:
            candidata = interpretar(resposta.texto)
            problemas = verificar(candidata, entrada)
        except RespostaInvalida as erro:
            candidata, problemas = None, [str(erro)]
        historico.append(Tentativa(**resposta.model_dump(), problemas=problemas,
                                   segundos=round(time.perf_counter() - comeco, 2)))
        if problemas:
            # As APIs recusam mensagem vazia, então uma resposta em branco vira um aviso
            mensagens = pedir_correcao(mensagens, resposta.texto.strip() or "(resposta vazia)", problemas)
        else:
            conteudo = candidata

    explicacao = Explicacao(
        entrada=entrada, conteudo=conteudo or explicacao_padrao(entrada),
        origem="llm" if conteudo else "padrao", prompt=prompt, llm=cliente.nome if cliente else None,
        modelo_llm=cliente.modelo if cliente else None, historico=historico, erro=erro_acesso,
        segundos=round(time.perf_counter() - inicio, 2))
    # As respostas do paciente não vão para o log; os problemas podem citar o código de um fator
    logger.info("Explicação gerada", extra={"dados": {
        **explicacao.model_dump(include={"origem", "prompt", "modelo_llm", "erro", "segundos"}),
        "tentativas": len(historico), "problemas": [p for t in historico for p in t.problemas]}})
    return explicacao


def carregar_triagem(experimento: Path = EXPERIMENTO_PADRAO,
                     fase1: bool = False) -> tuple[Triagem, pd.DataFrame]:
    """Treina o modelo descrito em um experimento e devolve também os pacientes de validação."""
    salvo = json.loads(Path(experimento).read_text(encoding="utf-8"))
    if salvo["modelo"] != "xgboost":
        raise ValueError("As explicações usam apenas experimentos do XGBoost")
    escolhido = salvo["referencia_fase1" if fase1 else "melhor"]
    features = escolhido.get("features", list(FEATURES))
    X_train, X_val, _, y_train, y_val, _ = separar_conjuntos(preparar_dados(carregar_dados()))
    modelo = construir_modelo("xgboost", escolhido["parametros"], features)
    modelo.fit(X_train[features], y_train)
    pontos = pontos_de_operacao(y_val, modelo.predict_proba(X_val[features])[:, 1]).set_index("criterio")
    limiar = pontos.loc[f"Recall >= {RECALL_ALVO:.0%}", "limiar"]
    return Triagem(modelo, limiar, features), X_val


def escolher_paciente(triagem: Triagem, X: pd.DataFrame, perfil: str) -> int:
    """Posição de um paciente típico: maior score, mais próximo do limiar ou menor score."""
    scores = triagem.modelo.predict_proba(X[triagem.features])[:, 1]
    return int({"alto": scores.argmax(), "limiar": np.abs(scores - triagem.limiar).argmin(),
                "baixo": scores.argmin()}[perfil])


def corpo_em_texto(e: EntradaExplicacao, c: SaidaExplicacao) -> str:
    """Explicação legível, sem dizer quem a escreveu.

    O valor mostrado vem da entrada, e não da LLM: se o texto inverter um fato, a
    contradição fica visível para o médico.
    """
    recebidos = {f.codigo: f for f in e.fatores_aumentam + e.fatores_reduzem}
    linhas = [c.resumo]
    for titulo, fatores in (("Aumentam o score", c.fatores_aumentam), ("Reduzem o score", c.fatores_reduzem)):
        if fatores:
            linhas += ["", f"{titulo}:"]
        for f in fatores:
            original = recebidos.get(f.codigo)
            rotulo = f"{original.nome} ({original.valor})" if original else f"{f.codigo} (não recebido)"
            linhas.append(f"- {rotulo}: {f.explicacao}")
    return "\n".join([*linhas, "", f"Próximo passo: {c.proximo_passo}"])


def em_texto(explicacao: Explicacao) -> str:
    """Versão completa, para o terminal."""
    e = explicacao.entrada
    autor = explicacao.modelo_llm if explicacao.origem == "llm" else "texto padrão"
    return "\n".join([
        f"Score {e.score:.2f} | limiar {e.limiar:.2f} | {'SINALIZADO' if e.sinalizado else 'não sinalizado'}",
        "", corpo_em_texto(e, explicacao.conteudo), "", explicacao.aviso,
        f"[origem: {explicacao.origem} ({autor}), prompt: {explicacao.prompt}]"])


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explicação de uma triagem em linguagem natural")
    parser.add_argument("--experimento", type=Path, default=EXPERIMENTO_PADRAO)
    parser.add_argument("--fase1", action="store_true", help="usa o modelo da Fase 1, com as 21 perguntas")
    parser.add_argument("--llm", choices=ADAPTERS, help="sem esta opção, usa o texto padrão")
    parser.add_argument("--prompt", choices=PROMPTS, default=PROMPT_PADRAO)
    paciente = parser.add_mutually_exclusive_group()
    paciente.add_argument("--perfil", choices=["alto", "limiar", "baixo"], default="alto")
    paciente.add_argument("--indice", type=int, help="posição do paciente no conjunto de validação")
    parser.add_argument("--mostrar-prompt", action="store_true", help="mostra as mensagens sem consultar a LLM")
    parser.add_argument("--json", action="store_true", help="mostra o resultado completo em JSON")
    args = parser.parse_args(argumentos)

    configurar_logs()
    triagem, pacientes = carregar_triagem(args.experimento, args.fase1)
    if args.indice is not None and not 0 <= args.indice < len(pacientes):
        parser.error(f"--indice deve estar entre 0 e {len(pacientes) - 1}")
    posicao = args.indice if args.indice is not None else escolher_paciente(triagem, pacientes, args.perfil)
    entrada = triagem.avaliar(pacientes.iloc[posicao].to_dict())

    if args.mostrar_prompt:
        for mensagem in montar_mensagens(entrada, args.prompt):
            print(f"===== {mensagem['role']} =====\n{mensagem['content']}\n")
        return
    cliente = None
    if args.llm:
        try:
            cliente = criar_cliente(args.llm)
        except ErroLLM as erro:
            parser.error(f"{args.llm} não configurado: {erro}")
    explicacao = explicar(entrada, cliente, args.prompt)
    print(explicacao.model_dump_json(indent=2) if args.json else em_texto(explicacao))


if __name__ == "__main__":
    main()
