"""Gera a explicação de uma triagem.

Uso (a partir desta pasta do projeto):
    python -m src.explicacao.gerar --mostrar-prompt        # só mostra o que seria enviado
    python -m src.explicacao.gerar --perfil limiar         # consulta a LLM configurada
    python -m src.explicacao.gerar --indice 10 --prompt v3

Sem LLM configurada, ou se ela falhar, o texto padrão é usado. Os pacientes vêm do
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
from src.explicacao.cliente import ClienteHTTP, ClienteLLM, ErroLLM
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


class Explicacao(BaseModel):
    """Explicação pronta para uso, com a origem do texto."""
    entrada: EntradaExplicacao
    conteudo: SaidaExplicacao
    aviso: str = AVISO
    origem: str                 # "llm" ou "padrao"
    prompt: str
    modelo_llm: str | None = None
    tentativas: int = 0
    problemas: list[str] = []   # o que reprovou as tentativas anteriores
    segundos: float = 0.0


def explicar(entrada: EntradaExplicacao, cliente: ClienteLLM | None,
             prompt: str = PROMPT_PADRAO, tentativas: int = TENTATIVAS) -> Explicacao:
    """Consulta a LLM, verifica a resposta e recorre ao texto padrão se necessário."""
    inicio = time.perf_counter()
    mensagens = montar_mensagens(entrada, prompt)
    problemas: list[str] = []
    conteudo, origem, usadas = None, "padrao", 0

    while cliente is not None and conteudo is None and usadas < tentativas:
        usadas += 1
        try:
            resposta = cliente.completar(mensagens)
        except ErroLLM as erro:
            problemas.append(str(erro))
            break                       # o atraso não compensa: o texto padrão atende
        try:
            candidata = interpretar(resposta)
            encontrados = verificar(candidata, entrada)
        except RespostaInvalida as erro:
            candidata, encontrados = None, [str(erro)]
        if encontrados:
            problemas.extend(encontrados)
            mensagens = pedir_correcao(mensagens, resposta, encontrados)
        else:
            conteudo, origem = candidata, "llm"

    explicacao = Explicacao(
        entrada=entrada, conteudo=conteudo or explicacao_padrao(entrada), origem=origem, prompt=prompt,
        modelo_llm=cliente.modelo if cliente else None, tentativas=usadas, problemas=problemas,
        segundos=round(time.perf_counter() - inicio, 2))
    # As respostas do paciente não vão para o log; os problemas podem citar o código de um fator
    logger.info("Explicação gerada", extra={"dados": explicacao.model_dump(
        include={"origem", "prompt", "modelo_llm", "tentativas", "problemas", "segundos"})})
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


def em_texto(explicacao: Explicacao) -> str:
    """Versão legível, para o terminal."""
    e, c = explicacao.entrada, explicacao.conteudo
    nomes = {f.codigo: f.nome for f in e.fatores_aumentam + e.fatores_reduzem}
    linhas = [f"Score {e.score:.2f} | limiar {e.limiar:.2f} | "
              f"{'SINALIZADO' if e.sinalizado else 'não sinalizado'}", "", c.resumo]
    for titulo, fatores in (("Aumentam o score", c.fatores_aumentam), ("Reduzem o score", c.fatores_reduzem)):
        if fatores:
            linhas += ["", f"{titulo}:", *(f"- {nomes[f.codigo]}: {f.explicacao}"
                                           if not f.explicacao.startswith(nomes[f.codigo])
                                           else f"- {f.explicacao}" for f in fatores)]
    linhas += ["", f"Próximo passo: {c.proximo_passo}", "", explicacao.aviso,
               f"[origem: {explicacao.origem}, prompt: {explicacao.prompt}]"]
    return "\n".join(linhas)


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explicação de uma triagem em linguagem natural")
    parser.add_argument("--experimento", type=Path, default=EXPERIMENTO_PADRAO)
    parser.add_argument("--fase1", action="store_true", help="usa o modelo da Fase 1, com as 21 perguntas")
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
    try:
        cliente = ClienteHTTP.do_ambiente()
    except ErroLLM as erro:
        logger.warning("LLM não configurada (%s); usando o texto padrão", erro)
        cliente = None
    explicacao = explicar(entrada, cliente, args.prompt)
    print(explicacao.model_dump_json(indent=2) if args.json else em_texto(explicacao))


if __name__ == "__main__":
    main()
