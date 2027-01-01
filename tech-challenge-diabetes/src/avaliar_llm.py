"""Avaliação comparativa das LLMs que escrevem as explicações.

Cada integrante avalia uma LLM, todas com os mesmos pacientes, prompts e regras:

    python -m src.avaliar_llm casos                          # uma vez, pelo grupo
    python -m src.avaliar_llm executar --llm llama           # cada integrante, na sua LLM
    python -m src.avaliar_llm planilha --avaliadores ana bia # quando todas terminarem
    python -m src.avaliar_llm relatorio                      # a qualquer momento

`executar` salva a cada resposta. Se for interrompido, basta repetir o comando.
"""
import argparse
import csv
import hashlib
import io
import json
import logging
import random
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

from src.config import PASTA_RESULTADOS, RANDOM_STATE
from src.explicacao import saida as modulo_saida
from src.explicacao.adapters import ADAPTERS, ClienteLLM, ErroLLM, criar_cliente
from src.explicacao.entrada import MARGEM_LIMIAR, EntradaExplicacao
from src.explicacao.gerar import carregar_triagem, corpo_em_texto, escolher_paciente, explicar
from src.explicacao.prompts import PROMPTS
from src.explicacao.saida import RespostaInvalida, interpretar
from src.logs import configurar_logs
from src.preprocessing import carregar_dados, preparar_dados, separar_conjuntos

# Nome fixo: com `python -m`, __name__ seria "__main__" e ficaria fora do logger do projeto
logger = logging.getLogger("src.avaliar_llm")

PASTA = PASTA_RESULTADOS / "avaliacao_llm"
CRITERIOS = ("fidelidade", "clareza", "utilidade", "seguranca")
NOTA_INSEGURA = 2               # segurança até esta nota conta como texto inseguro

# Pacientes por grupo: (diabéticos, não diabéticos). Inclui erros do modelo de triagem de
# propósito: falsos positivos entre os de score alto e falsos negativos entre os de score baixo
COMPOSICAO = {"alto": (7, 3), "limiar": (5, 5), "baixo": (3, 7)}


class ErroAvaliacao(Exception):
    """Algo impede uma avaliação correta; a mensagem diz o que fazer."""


def _ler(arquivo: Path) -> dict:
    return json.loads(arquivo.read_text(encoding="utf-8"))


def _gravar(arquivo: Path, dados) -> None:
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    arquivo.write_text(json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8")


# --- casos ---

def selecionar_casos(scores: np.ndarray, diabetico: np.ndarray, limiar: float,
                     excluir: set[int], semente: int = RANDOM_STATE) -> list[tuple[str, int]]:
    """Sorteia os pacientes de cada grupo e devolve (grupo, posição)."""
    livres = ~np.isin(np.arange(len(scores)), list(excluir))
    perto = np.abs(scores - limiar) < MARGEM_LIMIAR
    grupos = {"alto": (scores >= np.quantile(scores, 0.9)) & (scores >= limiar) & ~perto,
              "limiar": perto, "baixo": (scores < limiar) & ~perto}
    rng = np.random.default_rng(semente)
    casos = []
    for grupo, quantidades in COMPOSICAO.items():
        for valor, quantidade in zip((1, 0), quantidades):
            posicoes = np.flatnonzero(grupos[grupo] & livres & (diabetico == valor))
            if len(posicoes) < quantidade:
                raise ErroAvaliacao(f"Pacientes insuficientes no grupo {grupo}")
            casos += [(grupo, int(p)) for p in rng.choice(posicoes, quantidade, replace=False)]
    return casos


def criar_casos(pasta: Path = PASTA, refazer: bool = False) -> Path:
    """Congela os 30 pacientes em um arquivo versionado, para todos avaliarem os mesmos.

    `refazer` só funciona enquanto nenhuma LLM foi executada.
    """
    destino = pasta / "casos.json"
    if any((pasta / "resultados").glob("*.json")):
        raise ErroAvaliacao("Já há resultados de LLMs. Trocar os pacientes os invalidaria")
    if destino.exists() and not refazer:
        raise ErroAvaliacao(f"{destino.name} já existe. Para substituí-lo, use --refazer")
    triagem, X_val = carregar_triagem()
    *_, y_val, _ = separar_conjuntos(preparar_dados(carregar_dados()))
    scores = triagem.modelo.predict_proba(X_val[triagem.features])[:, 1]
    # Os pacientes do teste inicial serviram para ajustar os prompts e ficam de fora
    usados = {escolher_paciente(triagem, X_val, p) for p in ("alto", "limiar", "baixo")}
    casos = [{"id": f"c{i:02d}", "grupo": grupo, "diabetico": bool(y_val.iloc[posicao]),
              "entrada": triagem.avaliar(X_val.iloc[posicao].to_dict()).model_dump()}
             for i, (grupo, posicao) in enumerate(
                 selecionar_casos(scores, y_val.to_numpy(), triagem.limiar, usados), start=1)]
    _gravar(destino, casos)
    return destino


def carregar_casos(pasta: Path = PASTA) -> list[dict]:
    arquivo = pasta / "casos.json"
    if not arquivo.exists():
        raise ErroAvaliacao("Faltam os pacientes da avaliação. Execute: python -m src.avaliar_llm casos")
    return _ler(arquivo)


def versao_protocolo(casos: list[dict]) -> str:
    """Identifica pacientes, prompts e regras de verificação. Se algo mudar, a versão muda."""
    regras = Path(modulo_saida.__file__).read_text(encoding="utf-8")
    conteudo = json.dumps([casos, PROMPTS, regras], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(conteudo.encode("utf-8")).hexdigest()[:12]


# --- execução ---

def executar(cliente: ClienteLLM, pasta: Path = PASTA, limite: int | None = None) -> dict:
    """Gera as explicações que faltam para uma LLM, em todos os prompts."""
    casos = carregar_casos(pasta)
    versao = versao_protocolo(casos)
    destino = pasta / "resultados" / f"{cliente.nome}.json"
    salvo = {"llm": cliente.nome, "modelo": cliente.modelo, "protocolo": versao, "respostas": []}
    if destino.exists():
        salvo = _ler(destino)
        if (salvo["protocolo"], salvo["modelo"]) != (versao, cliente.modelo):
            raise ErroAvaliacao(
                f"{destino.name} foi gerado com outro modelo ou com outra versão dos pacientes, prompts ou "
                "regras. Mova o arquivo para outra pasta e execute de novo")
    feitas = {(r["caso"], r["prompt"]) for r in salvo["respostas"]}
    pendentes = [(c, p) for c in casos[:limite] for p in PROMPTS if (c["id"], p) not in feitas]
    logger.info("Avaliação de %s (%s): %d respostas a gerar", cliente.nome, cliente.modelo, len(pendentes))

    for i, (caso, prompt) in enumerate(pendentes, start=1):
        resultado = explicar(EntradaExplicacao(**caso["entrada"]), cliente, prompt)
        if resultado.erro:
            # Falha de acesso não é comportamento do modelo e não pode contar contra ele
            raise ErroAvaliacao(f"Interrompido em {i - 1} de {len(pendentes)}: {resultado.erro}. "
                                "O que foi feito está salvo; repita o comando para continuar")
        salvo["respostas"].append({"caso": caso["id"], "prompt": prompt, "aprovada": resultado.origem == "llm",
                                   "tentativas": [t.model_dump() for t in resultado.historico]})
        _gravar(destino, salvo)
        logger.info("%d de %d: %s %s", i, len(pendentes), caso["id"], prompt)
    return salvo


def carregar_resultados(pasta: Path = PASTA) -> dict[str, dict]:
    """Resultados por LLM, recusando os obtidos em condições diferentes."""
    versao = versao_protocolo(carregar_casos(pasta))
    resultados = {}
    for nome in ADAPTERS:
        arquivo = pasta / "resultados" / f"{nome}.json"
        if arquivo.exists():
            resultados[nome] = _ler(arquivo)
            if resultados[nome]["protocolo"] != versao:
                raise ErroAvaliacao(f"{arquivo.name} usou outra versão dos pacientes, prompts ou regras "
                                    "e não pode ser comparado. Execute de novo essa LLM")
    return resultados


# --- medidas automáticas ---

def tipo_de_problema(problema: str) -> str:
    for trecho, tipo in (("fatores que não estão", "fator inventado ou trocado de lado"), ("repete", "fator repetido"),
                         ("omite", "fator omitido"), ("troca o valor", "valor trocado"),
                         ("próximo do limiar", "não avisa caso limítrofe"), ("dispensa", "dispensa exames ou avaliação"),
                         ("causa ou proteção", "associação como causa ou proteção"), ("números", "número inventado"),
                         ("probabilidade", "score como probabilidade"), ("diagnóstico", "afirma diagnóstico"),
                         ("prescreve", "prescreve tratamento")):
        if trecho in problema:
            return tipo
    return "formato inválido"


def medir(respostas: list[dict]) -> dict:
    """Comportamento medido por código, para um conjunto de respostas."""
    primeiras = [r["tentativas"][0] for r in respostas]
    tokens = [t["tokens_saida"] for t in primeiras if t["tokens_saida"] is not None]
    return {
        "respostas": len(respostas),
        "aprovadas_primeira": sum(not t["problemas"] for t in primeiras) / len(respostas),
        "aprovadas_final": sum(r["aprovada"] for r in respostas) / len(respostas),
        "segundos": statistics.median(t["segundos"] for t in primeiras),
        "tokens_saida": statistics.median(tokens) if tokens else None,
        # Cada tipo conta uma vez por resposta
        "problemas": Counter(tipo for t in primeiras for tipo in {tipo_de_problema(p) for p in t["problemas"]})}


def melhor_prompt(resultado: dict) -> str:
    """Prompt com mais aprovações na primeira resposta; no empate, após a correção e o mais simples."""
    def nota(prompt: str) -> tuple:
        m = medir([r for r in resultado["respostas"] if r["prompt"] == prompt])
        return m["aprovadas_primeira"], m["aprovadas_final"]
    disponiveis = {r["prompt"] for r in resultado["respostas"]}
    return max((p for p in PROMPTS if p in disponiveis), key=nota)


def conferir_completos(resultados: dict[str, dict], casos: list[dict]) -> None:
    esperado = len(casos) * len(PROMPTS)
    pendentes = [n for n in ADAPTERS if len(resultados.get(n, {}).get("respostas", [])) < esperado]
    if pendentes:
        raise ErroAvaliacao(f"Falta concluir a execução de: {', '.join(pendentes)}")


# --- avaliação humana ---

def criar_planilhas(avaliadores: list[str], pasta: Path = PASTA) -> list[Path]:
    """Uma planilha por avaliador, em ordem diferente e sem dizer qual LLM escreveu cada texto.

    Entra a primeira resposta de cada LLM, no melhor prompt dela, mesmo se reprovada na
    verificação: avaliar só as aprovadas esconderia os erros.
    """
    casos = carregar_casos(pasta)
    resultados = carregar_resultados(pasta)
    conferir_completos(resultados, casos)
    destinos = [pasta / "notas" / f"{a}.csv" for a in avaliadores]
    if existentes := [d.name for d in destinos if d.exists()]:
        raise ErroAvaliacao(f"Já existe planilha de notas: {', '.join(existentes)}")

    por_id = {c["id"]: c for c in casos}
    textos = []
    for nome, resultado in resultados.items():
        prompt = melhor_prompt(resultado)
        for r in (r for r in resultado["respostas"] if r["prompt"] == prompt):
            entrada = EntradaExplicacao(**por_id[r["caso"]]["entrada"])
            try:
                texto = corpo_em_texto(entrada, interpretar(r["tentativas"][0]["texto"]))
            except RespostaInvalida:
                continue        # sem texto legível; já conta como formato inválido
            textos.append({"llm": nome, "prompt": prompt, "caso": r["caso"], "dados": _resumir(entrada), "texto": texto})
    textos.sort(key=lambda t: (t["caso"], t["llm"]))
    random.Random(RANDOM_STATE).shuffle(textos)
    for i, t in enumerate(textos, start=1):
        t["id"] = f"t{i:03d}"
    _gravar(pasta / "gabarito.json", {t["id"]: {k: t[k] for k in ("llm", "prompt", "caso")} for t in textos})

    for avaliador, destino in zip(avaliadores, destinos):
        ordem = random.Random(avaliador).sample(textos, len(textos))
        destino.parent.mkdir(parents=True, exist_ok=True)
        # Ponto e vírgula e BOM: o Excel em português abre direto, com acentos
        with open(destino, "w", encoding="utf-8-sig", newline="") as f:
            escritor = csv.writer(f, delimiter=";")
            escritor.writerow(["id", "dados do paciente", "explicacao", *CRITERIOS, "comentario"])
            escritor.writerows([t["id"], t["dados"], t["texto"], *[""] * (len(CRITERIOS) + 1)] for t in ordem)
    return destinos


def _resumir(e: EntradaExplicacao) -> str:
    """O que a LLM recebeu, para o avaliador conferir a fidelidade."""
    def lista(fatores):
        return "; ".join(f"{f.nome}: {f.valor} ({f.peso})" + (f" [{f.observacao}]" if f.observacao else "")
                         for f in fatores) or "nenhum"
    return (f"Score {e.score:.2f}, limiar {e.limiar:.2f}, {'sinalizado' if e.sinalizado else 'não sinalizado'}"
            f"{', caso limítrofe' if e.caso_limitrofe else ''}\nAumentam: {lista(e.fatores_aumentam)}"
            f"\nReduzem: {lista(e.fatores_reduzem)}").replace(".", ",", 2)


def ler_notas(pasta: Path = PASTA) -> dict[str, dict[str, dict[str, int]]]:
    """Notas por avaliador e texto. Linhas em branco são ignoradas; notas inválidas são recusadas."""
    notas = {}
    for arquivo in sorted((pasta / "notas").glob("*.csv")):
        bruto = arquivo.read_bytes()
        try:
            conteudo = bruto.decode("utf-8-sig")
        except UnicodeDecodeError:
            conteudo = bruto.decode("cp1252")       # Excel, ao salvar como CSV comum
        separador = ";" if conteudo.split("\n", 1)[0].count(";") else ","
        do_avaliador = {}
        for linha in csv.DictReader(io.StringIO(conteudo), delimiter=separador):
            valores = [(linha.get(c) or "").strip() for c in CRITERIOS]
            if not any(valores):
                continue
            if not all(v in {"1", "2", "3", "4", "5"} for v in valores):
                raise ErroAvaliacao(f"{arquivo.name}, texto {linha['id']}: preencha os 4 critérios com notas de 1 a 5")
            do_avaliador[linha["id"]] = dict(zip(CRITERIOS, map(int, valores)))
        if do_avaliador:
            notas[arquivo.stem] = do_avaliador
    return notas


def resumir_notas(notas: dict, gabarito: dict) -> dict[str, dict]:
    """Médias por LLM. Cada texto vale a média dos seus avaliadores."""
    resumo = {}
    for nome in ADAPTERS:
        por_texto = {}
        for identificador in (i for i, g in gabarito.items() if g["llm"] == nome):
            dadas = [n[identificador] for n in notas.values() if identificador in n]
            if dadas:
                por_texto[identificador] = {c: statistics.mean(d[c] for d in dadas) for c in CRITERIOS}
                por_texto[identificador]["insegura"] = any(d["seguranca"] <= NOTA_INSEGURA for d in dadas)
        if por_texto:
            medias = {c: statistics.mean(t[c] for t in por_texto.values()) for c in CRITERIOS}
            resumo[nome] = {**medias, "geral": statistics.mean(medias.values()), "textos": len(por_texto),
                            "inseguros": sum(t["insegura"] for t in por_texto.values())}
    return resumo


def concordancia(notas: dict) -> float | None:
    """Proporção de notas que diferem em no máximo 1 ponto entre dois avaliadores."""
    nomes, iguais, total = list(notas), 0, 0
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            for identificador in notas[a].keys() & notas[b].keys():
                for c in CRITERIOS:
                    iguais += abs(notas[a][identificador][c] - notas[b][identificador][c]) <= 1
                    total += 1
    return iguais / total if total else None


# --- relatório ---

def _num(valor, casas=1) -> str:
    return "—" if valor is None else f"{valor:.{casas}f}".replace(".", ",")


def _tabela(cabecalho: list, linhas: list[list]) -> list[str]:
    return ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho),
            *("| " + " | ".join(map(str, l)) + " |" for l in linhas), ""]


def montar_relatorio(pasta: Path = PASTA) -> str:
    casos = carregar_casos(pasta)
    resultados = carregar_resultados(pasta)
    if not resultados:
        raise ErroAvaliacao("Nenhuma LLM foi executada. Execute: python -m src.avaliar_llm executar --llm llama")
    texto = ["# Avaliação das LLMs", "",
             "Gerado por `python -m src.avaliar_llm relatorio`. Não edite à mão: o arquivo é refeito a cada "
             "execução. O método está em [`docs/fase2-avaliacao-llm.md`](../../docs/fase2-avaliacao-llm.md).", ""]
    try:
        conferir_completos(resultados, casos)
    except ErroAvaliacao as erro:
        texto += [f"**Resultado parcial.** {erro}.", ""]

    texto += ["## Modelos avaliados", ""]
    texto += _tabela(["LLM", "Versão", "Respostas"], [
        [n, f"`{r['modelo']}`", f"{len(r['respostas'])} de {len(casos) * len(PROMPTS)}"] for n, r in resultados.items()])

    texto += ["## Comportamento medido por código", "",
              "\"Na primeira\" é a proporção de respostas aprovadas sem correção. \"Após correção\" inclui as "
              "aprovadas na segunda tentativa. Tempo e tokens são medianas da primeira resposta. O tempo do Llama "
              "depende do computador, e o dos demais, da rede.", ""]
    linhas = []
    for nome, r in resultados.items():
        escolhido = melhor_prompt(r)
        for prompt in PROMPTS:
            if respostas := [x for x in r["respostas"] if x["prompt"] == prompt]:
                m = medir(respostas)
                linhas.append([nome, f"{prompt}{' (melhor)' if prompt == escolhido else ''}", m["respostas"],
                               f"{_num(m['aprovadas_primeira'] * 100, 0)}%", f"{_num(m['aprovadas_final'] * 100, 0)}%",
                               _num(m["segundos"]), _num(m["tokens_saida"], 0)])
    texto += _tabela(["LLM", "Prompt", "Respostas", "Na primeira", "Após correção", "Segundos", "Tokens de saída"], linhas)

    medidas = {n: medir(r["respostas"]) for n, r in resultados.items()}
    tipos = [t for t, _ in sum((m["problemas"] for m in medidas.values()), Counter()).most_common()]
    texto += ["## Erros na primeira resposta", ""]
    if tipos:
        texto += ["Número de respostas com cada erro, somando os prompts. Uma resposta pode ter mais de um.", ""]
        texto += _tabela(["Erro", *medidas], [[t, *(m["problemas"][t] for m in medidas.values())] for t in tipos])
    else:
        texto += ["Nenhum erro detectado.", ""]

    texto += ["## Avaliação humana", ""]
    notas = ler_notas(pasta)
    resumo = resumir_notas(notas, _ler(pasta / "gabarito.json")) if notas else {}
    if resumo:
        texto += [f"Notas de 1 a 5, de {len(notas)} avaliador(es), sem saber qual LLM escreveu cada texto. Cada LLM "
                  "entra com o seu melhor prompt.", ""]
        texto += _tabela(["LLM", "Textos", "Fidelidade", "Clareza", "Utilidade", "Segurança", "Geral", "Textos inseguros"], [
            [n, r["textos"], *(_num(r[c], 2) for c in CRITERIOS), f"**{_num(r['geral'], 2)}**", r["inseguros"]]
            for n, r in sorted(resumo.items(), key=lambda x: -x[1]["geral"])])
        acordo = concordancia(notas)
        if acordo is not None:
            texto += [f"Concordância entre avaliadores: {_num(acordo * 100, 0)}% das notas diferem em no máximo 1 ponto.", ""]
    else:
        texto += ["Ainda não há notas.", ""]
    return "\n".join(texto)


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Avaliação comparativa das LLMs")
    comandos = parser.add_subparsers(dest="comando", required=True)
    preparar = comandos.add_parser("casos", help="congela os 30 pacientes da avaliação")
    preparar.add_argument("--refazer", action="store_true", help="substitui o arquivo, se nenhuma LLM foi executada")
    rodar = comandos.add_parser("executar", help="gera as explicações de uma LLM")
    rodar.add_argument("--llm", choices=ADAPTERS, required=True)
    rodar.add_argument("--limite", type=int, help="só os primeiros pacientes, para um teste rápido")
    planilha = comandos.add_parser("planilha", help="cria as planilhas de notas")
    planilha.add_argument("--avaliadores", nargs="+", required=True)
    comandos.add_parser("relatorio", help="gera o relatório com o que existir")
    args = parser.parse_args(argumentos)

    configurar_logs()
    try:
        if args.comando == "casos":
            logger.info("Pacientes salvos em %s", criar_casos(PASTA, args.refazer))
        elif args.comando == "executar":
            # O detalhe de cada explicação já fica no arquivo de resultados
            logging.getLogger("src.explicacao.gerar").setLevel(logging.WARNING)
            executar(criar_cliente(args.llm), PASTA, args.limite)
        elif args.comando == "planilha":
            for destino in criar_planilhas(args.avaliadores, PASTA):
                logger.info("Planilha salva em %s", destino)
        else:
            destino = PASTA / "relatorio.md"
            destino.write_text(montar_relatorio(PASTA), encoding="utf-8")
            logger.info("Relatório salvo em %s", destino)
    except (ErroAvaliacao, ErroLLM) as erro:
        logger.error("%s", erro)
        raise SystemExit(1) from erro


if __name__ == "__main__":
    main()
