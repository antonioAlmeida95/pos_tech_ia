"""Compara os experimentos salvos: tabelas, curvas de evolução e perguntas escolhidas.

Uso (a partir desta pasta do projeto):
    python -m src.comparar

Lê `reports/experimentos/*.json`, ignorando os testes `rapido`, e grava
`reports/comparacao_ag.md` e as figuras `reports/figures/fase2_*.png`. Pode ser
executado a qualquer momento: o relatório lista as execuções que ainda faltam.
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")       # grava as figuras sem abrir janela
import matplotlib.pyplot as plt

from src.config import FEATURES, PASTA_FIGURAS, PASTA_RESULTADOS
from src.explicacao.rotulos import NOMES
from src.logs import configurar_logs
from src.otimizar import ALEATORIA, PASTA_EXPERIMENTOS

# Nome fixo: com `python -m`, __name__ seria "__main__" e ficaria fora do logger do projeto
logger = logging.getLogger("src.comparar")

RELATORIO = PASTA_RESULTADOS / "comparacao_ag.md"
CONFIGS_AG = ("refinamento", "equilibrado", "exploracao")
ORDEM = (*CONFIGS_AG, ALEATORIA)
SEMENTES_PLANEJADAS = (42, 1, 2)
MODELO_FINAL = "xgboost"

# Execuções previstas em docs/fase2-plano.md
PLANEJADAS = [(MODELO_FINAL, c, s) for c in ORDEM for s in SEMENTES_PLANEJADAS] + [
    ("random_forest", "equilibrado", 42), ("regressao_logistica", "equilibrado", 42)]

# Cor fixa por configuração, distinguível por daltônicos; a referência fica em cinza
CORES = {"refinamento": "#257de0", "equilibrado": "#f47230", "exploracao": "#00b894", ALEATORIA: "#666666"}
TINTA, TINTA_SUAVE, GRADE = "#191919", "#666666", "#e6e6e6"


def carregar_experimentos(pasta: Path = PASTA_EXPERIMENTOS) -> list[dict]:
    """Lê os experimentos completos, em ordem estável."""
    experimentos = []
    for arquivo in sorted(Path(pasta).glob("*.json")):
        salvo = json.loads(arquivo.read_text(encoding="utf-8"))
        if salvo["config"]["nome"] in ORDEM:
            experimentos.append(salvo)
    return sorted(experimentos, key=lambda e: (e["modelo"], ORDEM.index(e["config"]["nome"]),
                                               e["config"]["semente"]))


def checar_comparaveis(experimentos: list[dict]) -> None:
    """Impede comparar execuções do mesmo modelo feitas em condições diferentes."""
    condicoes: dict[str, set] = {}
    for e in experimentos:
        condicoes.setdefault(e["modelo"], set()).add(
            (e["config"]["avaliacoes"], e["penalidade"], e["amostra"]))
    for modelo, encontradas in condicoes.items():
        if len(encontradas) > 1:
            lista = "; ".join(f"avaliações={a}, penalidade={p}, amostra={m}" for a, p, m in sorted(encontradas))
            raise ValueError(f"Os experimentos de {modelo} não são comparáveis entre si: {lista}")


def tabela_execucoes(experimentos: list[dict]) -> pd.DataFrame:
    """Uma linha por execução."""
    linhas = []
    for e in experimentos:
        melhor, val = e["melhor"], e["melhor"]["validacao"]
        linhas.append({
            "modelo": e["modelo"], "config": e["config"]["nome"], "semente": e["config"]["semente"],
            "fitness": melhor["fitness"], "pr_auc_cv": melhor["pr_auc_cv"], "perguntas": melhor["n_perguntas"],
            "pr_auc_val": val["pr_auc"], "precisao_val": val["precisao"],
            "alarmes_val": val["alarmes_falsos_por_1000"], "minutos": e["segundos"] / 60})
    return pd.DataFrame(linhas)


def resumir(execucoes: pd.DataFrame) -> pd.DataFrame:
    """Média e desvio padrão amostral por modelo e configuração."""
    metricas = ["fitness", "pr_auc_cv", "perguntas", "pr_auc_val", "precisao_val", "alarmes_val"]
    grupos = execucoes.groupby(["modelo", "config"], sort=False)
    resumo = grupos[metricas].agg(["mean", "std"])
    resumo.insert(0, "sementes", grupos.size())
    return resumo


def comparar_com_aleatoria(execucoes: pd.DataFrame, modelo: str = MODELO_FINAL) -> pd.DataFrame:
    """Diferença de fitness entre cada configuração do AG e a busca aleatória, na mesma semente."""
    do_modelo = execucoes[execucoes["modelo"] == modelo]
    tabela = do_modelo.pivot(index="semente", columns="config", values="fitness")
    if ALEATORIA not in tabela:
        return pd.DataFrame()
    linhas = []
    for config in (c for c in CONFIGS_AG if c in tabela):
        diferenca = (tabela[config] - tabela[ALEATORIA]).dropna()
        if len(diferenca):
            linhas.append({"config": config, "pares": len(diferenca), "vitorias": int((diferenca > 0).sum()),
                           "media": diferenca.mean(), "menor": diferenca.min(), "maior": diferenca.max()})
    return pd.DataFrame(linhas)


def frequencia_perguntas(experimentos: list[dict], modelo: str = MODELO_FINAL) -> pd.Series:
    """Em quantas execuções do AG cada pergunta foi mantida."""
    do_ag = [e for e in experimentos if e["modelo"] == modelo and e["config"]["nome"] in CONFIGS_AG]
    contagem = {f: sum(f in e["melhor"]["features"] for e in do_ag) for f in FEATURES}
    return pd.Series(contagem, dtype=int).sort_values(ascending=False, kind="stable")


def melhor_do_ag(experimentos: list[dict], modelo: str = MODELO_FINAL) -> dict | None:
    """Execução do AG com maior fitness: o critério proposto para o modelo final."""
    do_ag = [e for e in experimentos if e["modelo"] == modelo and e["config"]["nome"] in CONFIGS_AG]
    return max(do_ag, key=lambda e: e["melhor"]["fitness"], default=None)


def faltantes(experimentos: list[dict]) -> list[tuple]:
    feitas = {(e["modelo"], e["config"]["nome"], e["config"]["semente"]) for e in experimentos}
    return [p for p in PLANEJADAS if p not in feitas]


# --- figuras ---

def _limpar(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRADE)
    ax.tick_params(colors=TINTA_SUAVE, length=0)
    ax.set_axisbelow(True)


def grafico_evolucao(experimentos: list[dict], modelo: str, destino: Path) -> None:
    """Melhor fitness por avaliações gastas: média das sementes e faixa do menor ao maior."""
    do_modelo = [e for e in experimentos if e["modelo"] == modelo]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for config in ORDEM:
        curvas = [pd.Series({h["avaliacoes"]: h["melhor"] for h in e["historico"]})
                  for e in do_modelo if e["config"]["nome"] == config]
        if not curvas:
            continue
        juntas = pd.concat(curvas, axis=1)
        sementes = f"{len(curvas)} semente{'s' if len(curvas) > 1 else ''}"
        nome = "busca aleatória" if config == ALEATORIA else f"AG {config}"
        ax.plot(juntas.index, juntas.mean(axis=1), color=CORES[config], linewidth=2,
                linestyle="--" if config == ALEATORIA else "-", label=f"{nome} ({sementes})")
        if len(curvas) > 1:
            ax.fill_between(juntas.index, juntas.min(axis=1), juntas.max(axis=1),
                            color=CORES[config], alpha=0.12, linewidth=0)
    referencia = do_modelo[0]["referencia_fase1"]["fitness"]
    ax.axhline(referencia, color=TINTA, linewidth=1, linestyle=":", label="Fase 1")
    ax.set_title(f"Evolução do melhor fitness ({modelo})", loc="left", color=TINTA, fontweight="bold")
    ax.set_xlabel("Avaliações gastas", color=TINTA_SUAVE)
    ax.set_ylabel("Melhor fitness até o momento", color=TINTA_SUAVE)
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    _limpar(ax)
    ax.legend(frameon=False, loc="lower right", labelcolor=TINTA)
    _salvar(fig, destino)


def grafico_perguntas(frequencia: pd.Series, execucoes_ag: int, destino: Path) -> None:
    """Quantas execuções do AG mantiveram cada pergunta."""
    dados = frequencia[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([NOMES[f] for f in dados.index], dados.values, color=CORES["refinamento"], height=0.6)
    for posicao, valor in enumerate(dados.values):
        ax.text(valor + execucoes_ag * 0.01, posicao, str(valor), va="center", color=TINTA_SUAVE, fontsize=9)
    ax.set_xlim(0, execucoes_ag * 1.05)
    ax.set_xticks([])
    ax.set_title(f"Execuções do AG que mantiveram cada pergunta (de {execucoes_ag})",
                 loc="left", color=TINTA, fontweight="bold")
    _limpar(ax)
    ax.tick_params(axis="y", labelcolor=TINTA)
    _salvar(fig, destino)


def _salvar(fig, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --- relatório ---

def _num(valor: float, casas: int = 4) -> str:
    return f"{valor:.{casas}f}".replace(".", ",")


def _media(linha: pd.Series, metrica: str, casas: int = 4, escala: float = 1) -> str:
    media, desvio = linha[(metrica, "mean")] * escala, linha[(metrica, "std")] * escala
    return _num(media, casas) if pd.isna(desvio) else f"{_num(media, casas)} ± {_num(desvio, casas)}"


def _tabela(cabecalho: list[str], linhas: list[list]) -> list[str]:
    return ["| " + " | ".join(cabecalho) + " |", "|" + "---|" * len(cabecalho),
            *("| " + " | ".join(str(c) for c in linha) + " |" for linha in linhas), ""]


def montar_relatorio(experimentos: list[dict], evolucao: dict[str, str], figura_perguntas: str | None) -> str:
    """Texto do relatório; os caminhos das figuras são relativos a `reports/`."""
    execucoes = tabela_execucoes(experimentos)
    resumo = resumir(execucoes)
    pendentes = faltantes(experimentos)
    texto = ["# Comparação dos experimentos do algoritmo genético", "",
             "Gerado por `python -m src.comparar`. Não edite à mão: o arquivo é refeito a cada execução.", ""]
    if pendentes:
        nomes = ", ".join(f"`{m}` `{c}` s{s}" for m, c, s in pendentes)
        verbo = "falta" if len(pendentes) == 1 else "faltam"
        texto += [f"**Resultado parcial: {verbo} {len(pendentes)} de {len(PLANEJADAS)} execuções planejadas.** {nomes}.", ""]

    texto += ["Valores em média ± desvio padrão entre sementes; sem desvio quando há uma só. As métricas de "
              "validação usam o limiar de recall de 90%. O conjunto de teste não foi usado.", ""]
    for modelo in resumo.index.get_level_values("modelo").unique():
        ref = next(e for e in experimentos if e["modelo"] == modelo)
        fase1, val = ref["referencia_fase1"], ref["referencia_fase1"]["validacao"]
        linhas = [["Fase 1", "—", _num(fase1["fitness"]), _num(fase1["pr_auc_cv"]), fase1["n_perguntas"],
                   _num(val["pr_auc"]), _num(val["precisao"] * 100, 1), _num(val["alarmes_falsos_por_1000"], 0)]]
        for config, linha in resumo.loc[modelo].iterrows():
            linhas.append([f"`{config}`", int(linha[("sementes", "")]), _media(linha, "fitness"),
                           _media(linha, "pr_auc_cv"), _media(linha, "perguntas", 1), _media(linha, "pr_auc_val"),
                           _media(linha, "precisao_val", 1, 100), _media(linha, "alarmes_val", 0)])
        texto += [f"## {modelo}", "", f"Orçamento de {ref['config']['avaliacoes']} avaliações por execução"
                  + (f", com {ref['amostra']:.0%} do treino na busca." if ref["amostra"] < 1 else "."), ""]
        texto += _tabela(["Configuração", "Sementes", "Fitness", "PR-AUC (CV)", "Perguntas", "PR-AUC (val.)",
                          "Precisão (val., %)", "Alarmes falsos por 1.000"], linhas)
        texto += [f"![Evolução do fitness de {modelo}]({evolucao[modelo]})", ""]

    pares = comparar_com_aleatoria(execucoes)
    if len(pares):
        texto += ["## O AG supera a busca aleatória?", "",
                  "Diferença de fitness na mesma semente. Positiva quando o AG foi melhor.", ""]
        texto += _tabela(["Configuração", "Vitórias do AG", "Diferença média", "Menor", "Maior"], [
            [f"`{p.config}`", f"{p.vitorias} de {p.pares}", _num(p.media), _num(p.menor), _num(p.maior)]
            for p in pares.itertuples()])
        texto += ["Com até 3 sementes, isto indica uma tendência e não é um teste estatístico.", ""]

    escolhido = melhor_do_ag(experimentos)
    if escolhido:
        m = escolhido["melhor"]
        retiradas = [NOMES[f] for f in FEATURES if f not in m["features"]]
        texto += ["## Candidato a modelo final", "",
                  "Critério: maior fitness entre as execuções do AG no XGBoost"
                  + (" feitas até agora." if pendentes else "."), "",
                  f"- **Execução:** `{escolhido['config']['nome']}`, semente {escolhido['config']['semente']}",
                  f"- **Fitness:** {_num(m['fitness'])}", f"- **Perguntas:** {m['n_perguntas']} de {len(FEATURES)}",
                  f"- **Retiradas:** {', '.join(retiradas) or 'nenhuma'}",
                  "- **Hiperparâmetros:** " + ", ".join(
                      f"`{k}` = {v if isinstance(v, int) else _num(v, 3)}" for k, v in m["parametros"].items()), ""]
    if figura_perguntas:
        texto += ["## Perguntas mantidas", "",
                  "Perguntas mantidas em todas as execuções são as mais estáveis. Uma pergunta retirada não é um "
                  "fator sem importância clínica: o modelo apenas não precisou dela.", "",
                  f"![Execuções que mantiveram cada pergunta]({figura_perguntas})", ""]

    texto += ["## Todas as execuções", ""]
    texto += _tabela(["Modelo", "Configuração", "Semente", "Fitness", "PR-AUC (CV)", "Perguntas", "PR-AUC (val.)", "Minutos"], [
        [e.modelo, f"`{e.config}`", e.semente, _num(e.fitness), _num(e.pr_auc_cv), e.perguntas,
         _num(e.pr_auc_val), _num(e.minutos, 1)] for e in execucoes.itertuples()])
    return "\n".join(texto)


def comparar(pasta: Path = PASTA_EXPERIMENTOS, relatorio: Path = RELATORIO, figuras: Path = PASTA_FIGURAS) -> str:
    """Gera figuras e relatório a partir dos experimentos salvos."""
    experimentos = carregar_experimentos(pasta)
    if not experimentos:
        raise ValueError(f"Nenhum experimento completo em {pasta}. Execute antes: python -m src.otimizar")
    checar_comparaveis(experimentos)

    def relativo(arquivo: Path) -> str:
        return arquivo.relative_to(relatorio.parent).as_posix()

    evolucao = {}
    for modelo in dict.fromkeys(e["modelo"] for e in experimentos):
        destino = figuras / f"fase2_evolucao_{modelo}.png"
        grafico_evolucao(experimentos, modelo, destino)
        evolucao[modelo] = relativo(destino)

    figura_perguntas = None
    execucoes_ag = sum(e["modelo"] == MODELO_FINAL and e["config"]["nome"] in CONFIGS_AG for e in experimentos)
    if execucoes_ag > 1:        # com uma execução, a lista de retiradas já diz tudo
        destino = figuras / "fase2_perguntas_mantidas.png"
        grafico_perguntas(frequencia_perguntas(experimentos), execucoes_ag, destino)
        figura_perguntas = relativo(destino)

    texto = montar_relatorio(experimentos, evolucao, figura_perguntas)
    relatorio.parent.mkdir(parents=True, exist_ok=True)
    relatorio.write_text(texto, encoding="utf-8")
    logger.info("Relatório salvo em %s", relatorio, extra={"dados": {
        "execucoes": len(experimentos), "faltam": len(faltantes(experimentos))}})
    return texto


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compara os experimentos do algoritmo genético")
    parser.parse_args(argumentos)
    configurar_logs()
    try:
        comparar()
    except ValueError as erro:
        logger.error("%s", erro)
        raise SystemExit(1) from erro


if __name__ == "__main__":
    main()
