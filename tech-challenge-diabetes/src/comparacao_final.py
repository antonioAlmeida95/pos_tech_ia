"""Comparação final entre os modelos da Fase 1 e os otimizados, no conjunto de teste.

Uso (a partir desta pasta do projeto):
    python -m src.comparacao_final                  # ensaio: usa só a validação e não grava nada
    python -m src.comparacao_final --abrir-teste    # definitivo: usa o teste, uma única vez

O modelo final é escolhido pelo critério combinado antes de abrir o teste: a execução do
algoritmo genético (AG) com maior fitness no XGBoost. Depois de ver o teste, nada mais é
ajustado. Por isso o modo definitivo exige todos os experimentos prontos e se recusa a
rodar uma segunda vez.
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

from src.comparar import (MODELO_FINAL, _num, _tabela, carregar_experimentos, checar_comparaveis,
                          faltantes, melhor_do_ag)
from src.config import FEATURES, PASTA_RESULTADOS, RANDOM_STATE, RECALL_ALVO
from src.evaluate import metricas, metricas_por_subgrupo, pontos_de_operacao
from src.explicacao.rotulos import NOMES
from src.genetico.modelos import MODELOS, construir_modelo
from src.logs import configurar_logs
from src.otimizar import PASTA_EXPERIMENTOS
from src.preprocessing import carregar_dados, preparar_dados, separar_conjuntos

# Nome fixo: com `python -m`, __name__ seria "__main__" e ficaria fora do logger do projeto
logger = logging.getLogger("src.comparacao_final")

REAMOSTRAGENS = 1000
VERSOES = {"referencia_fase1": "Fase 1", "melhor": "Otimizado"}


class ErroComparacao(Exception):
    """A comparação não pode ser feita; a mensagem diz o motivo."""


def treinar(modelo: str, escolhido: dict, treino: tuple, validacao: tuple) -> dict:
    """Treina no treino completo e define o limiar na validação, para o recall-alvo."""
    features = escolhido.get("features", list(FEATURES))
    ajustado = construir_modelo(modelo, escolhido["parametros"], features)
    ajustado.fit(treino[0][features], treino[1])
    proba = ajustado.predict_proba(validacao[0][features])[:, 1]
    pontos = pontos_de_operacao(validacao[1], proba).set_index("criterio")
    return {"modelo": ajustado, "features": features,
            "limiar": float(pontos.loc[f"Recall >= {RECALL_ALVO:.0%}", "limiar"])}


def avaliar(treinado: dict, X: pd.DataFrame, y: pd.Series) -> dict:
    """Métricas no conjunto indicado, com o limiar já definido."""
    proba = treinado["modelo"].predict_proba(X[treinado["features"]])[:, 1]
    medidas = metricas(y, proba, treinado["limiar"])
    (_, falsos_positivos), (falsos_negativos, _) = medidas["matriz_confusao"]
    return {**medidas, "perguntas": len(treinado["features"]), "limiar": treinado["limiar"],
            "alarmes_falsos_por_1000": 1000 * falsos_positivos / len(y),
            "perdidos_por_1000": 1000 * falsos_negativos / len(y), "proba": proba}


def comparar_pareado(y, antes: dict, depois: dict, reamostragens: int = REAMOSTRAGENS) -> dict:
    """Diferença (otimizado - Fase 1) e intervalo de 95%, reamostrando os mesmos pacientes.

    O intervalo cobre a variação dos pacientes, e não a de treinar o modelo de novo.
    """
    y = np.asarray(y)
    medidas = {
        "pr_auc": lambda i, m: average_precision_score(y[i], m["proba"][i]),
        "recall": lambda i, m: recall_score(y[i], m["proba"][i] >= m["limiar"]),
        "precisao": lambda i, m: precision_score(y[i], m["proba"][i] >= m["limiar"], zero_division=0),
    }
    rng = np.random.default_rng(RANDOM_STATE)
    amostras = [rng.integers(0, len(y), len(y)) for _ in range(reamostragens)]
    todos = np.arange(len(y))
    resultado = {}
    for nome, medir in medidas.items():
        diferencas = [medir(i, depois) - medir(i, antes) for i in amostras]
        inferior, superior = np.percentile(diferencas, [2.5, 97.5])
        resultado[nome] = {"diferenca": float(medir(todos, depois) - medir(todos, antes)),
                           "inferior": float(inferior), "superior": float(superior)}
    return resultado


def comparar_subgrupos(X: pd.DataFrame, y, antes: dict, depois: dict) -> list[dict]:
    """Recall e precisão por sexo e renda, nas duas versões.

    Usa todas as colunas de X: sexo e renda são medidos mesmo que o modelo não os use.
    """
    tabelas = [metricas_por_subgrupo(X, y, (m["proba"] >= m["limiar"]).astype(int)) for m in (antes, depois)]
    return tabelas[0].merge(tabelas[1], on=["variavel", "grupo", "pacientes", "prevalencia"],
                            suffixes=("_fase1", "_otimizado")).to_dict("records")


def executar(abrir_teste: bool = False, pasta: Path = PASTA_EXPERIMENTOS, saida: Path = PASTA_RESULTADOS,
             reamostragens: int = REAMOSTRAGENS) -> str:
    """Faz a comparação e devolve o relatório. Só grava arquivos no modo definitivo."""
    destino = saida / "comparacao_final.json"
    if abrir_teste and destino.exists():
        raise ErroComparacao(f"O teste já foi aberto: veja {destino.with_suffix('.md').name}. "
                             "Usá-lo de novo invalidaria a comparação")
    experimentos = carregar_experimentos(pasta)
    checar_comparaveis(experimentos)
    escolhidos = {m: e for m in MODELOS if (e := melhor_do_ag(experimentos, m))}
    if MODELO_FINAL not in escolhidos:
        raise ErroComparacao(f"Falta ao menos uma execução do AG com {MODELO_FINAL}")
    if abrir_teste and (pendentes := faltantes(experimentos)):
        nomes = ", ".join(f"{m} {c} s{s}" for m, c, s in pendentes)
        raise ErroComparacao(f"Experimentos planejados ainda não concluídos: {nomes}")

    X_train, X_val, X_test, y_train, y_val, y_test = separar_conjuntos(preparar_dados(carregar_dados()))
    X, y = (X_test, y_test) if abrir_teste else (X_val, y_val)

    medidas, treinados = {}, {}
    for modelo, experimento in escolhidos.items():
        for versao in VERSOES:
            logger.info("Treinando %s (%s)", modelo, VERSOES[versao])
            treinados[modelo, versao] = treinar(modelo, experimento[versao], (X_train, y_train), (X_val, y_val))
            medidas[modelo, versao] = avaliar(treinados[modelo, versao], X, y)

    antes, depois = medidas[MODELO_FINAL, "referencia_fase1"], medidas[MODELO_FINAL, "melhor"]
    config = escolhidos[MODELO_FINAL]["config"]
    resultado = {
        "conjunto": "teste" if abrir_teste else "validacao",
        "data": datetime.now().isoformat(timespec="seconds"),
        "pacientes": len(y), "diabeticos": int(np.sum(y)),
        "escolhido": {"modelo": MODELO_FINAL, "config": config["nome"], "semente": config["semente"],
                      "fitness": escolhidos[MODELO_FINAL]["melhor"]["fitness"],
                      "features": treinados[MODELO_FINAL, "melhor"]["features"]},
        "modelos": [{"modelo": m, "versao": VERSOES[v], **{k: x for k, x in r.items() if k != "proba"}}
                    for (m, v), r in medidas.items()],
        "diferencas": comparar_pareado(y, antes, depois, reamostragens),
        "subgrupos": comparar_subgrupos(X, y, antes, depois)}
    texto = montar_relatorio(resultado)

    if abrir_teste:
        saida.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        destino.with_suffix(".md").write_text(texto, encoding="utf-8")
        # Mesmo formato esperado por src.explicacao.entrada.Triagem
        joblib.dump(treinados[MODELO_FINAL, "melhor"], saida / "modelo_fase2.joblib")
        logger.info("Comparação e modelo final salvos em %s", saida)
    return texto


# --- relatório ---

def _sinal(valor: float, casas: int) -> str:
    return ("+" if valor > 0 else "") + _num(valor, casas)


def montar_relatorio(r: dict) -> str:
    definitivo = r["conjunto"] == "teste"
    e = r["escolhido"]
    texto = ["# Comparação final: Fase 1 e modelos otimizados", ""]
    if definitivo:
        texto += [f"Conjunto de teste, aberto uma única vez em {r['data'][:10]}: {r['pacientes']} pacientes, "
                  f"{r['diabeticos']} diabéticos. Gerado por `python -m src.comparacao_final --abrir-teste`.", ""]
    else:
        texto += ["**ENSAIO NA VALIDAÇÃO. Não use estes números no relatório:** o limiar foi escolhido nos mesmos "
                  "pacientes. O conjunto de teste não foi usado.", ""]
    retiradas = [NOMES[f] for f in FEATURES if f not in e["features"]]
    texto += ["## Modelo final", "",
              f"{e['modelo']}, configuração `{e['config']}`, semente {e['semente']}, escolhido pelo maior fitness "
              f"({_num(e['fitness'])}) entre as execuções do AG.", "",
              f"- **Perguntas:** {len(e['features'])} de {len(FEATURES)}",
              f"- **Retiradas:** {', '.join(retiradas) or 'nenhuma'}", ""]

    texto += ["## Desempenho", "", f"Limiar definido na validação, para recall de {RECALL_ALVO:.0%}.", ""]
    texto += _tabela(["Modelo", "Versão", "Perguntas", "Recall (%)", "Precisão (%)", "F1", "ROC-AUC", "PR-AUC",
                      "Alarmes falsos por 1.000", "Diabéticos perdidos por 1.000"], [
        [m["modelo"], m["versao"], m["perguntas"], _num(m["recall"] * 100, 1), _num(m["precisao"] * 100, 1),
         _num(m["f1"], 3), _num(m["roc_auc"], 3), _num(m["pr_auc"], 3), _num(m["alarmes_falsos_por_1000"], 0),
         _num(m["perdidos_por_1000"], 0)] for m in r["modelos"]])

    texto += [f"## A diferença é real? ({e['modelo']})", "",
              "Otimizado menos Fase 1, com intervalo de 95% por reamostragem dos pacientes.", ""]
    linhas = []
    for nome, rotulo, escala, casas in (("pr_auc", "PR-AUC", 1, 4), ("recall", "Recall (pontos)", 100, 2),
                                        ("precisao", "Precisão (pontos)", 100, 2)):
        d = r["diferencas"][nome]
        if d["inferior"] > 0:
            leitura = "Otimizado melhor"
        elif d["superior"] < 0:
            leitura = "Otimizado pior"
        else:
            leitura = "Sem diferença clara"
        linhas.append([rotulo, _sinal(d["diferenca"] * escala, casas),
                       f"{_num(d['inferior'] * escala, casas)} a {_num(d['superior'] * escala, casas)}", leitura])
    texto += _tabela(["Medida", "Diferença", "Intervalo de 95%", "Leitura"], linhas)

    texto += [f"## Por sexo e renda ({e['modelo']})", ""]
    texto += _tabela(["Grupo", "Pacientes", "Recall Fase 1 (%)", "Recall otimizado (%)", "Variação (pontos)",
                      "Precisão Fase 1 (%)", "Precisão otimizado (%)"], [
        [f"{s['variavel']}: {s['grupo']}", s["pacientes"], _num(s["recall_fase1"] * 100, 1),
         _num(s["recall_otimizado"] * 100, 1), _sinal((s["recall_otimizado"] - s["recall_fase1"]) * 100, 1),
         _num(s["precisao_fase1"] * 100, 1), _num(s["precisao_otimizado"] * 100, 1)] for s in r["subgrupos"]])
    renda = [s for s in r["subgrupos"] if s["variavel"] == "Faixa de renda"]
    if renda:
        antes, depois = (max(s[c] for s in renda) - min(s[c] for s in renda) for c in ("recall_fase1", "recall_otimizado"))
        texto += [f"Distância de recall entre as faixas de renda: {_num(antes * 100, 1)} pontos na Fase 1 e "
                  f"{_num(depois * 100, 1)} no otimizado.", ""]
    return "\n".join(texto)


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Comparação final entre a Fase 1 e os modelos otimizados")
    parser.add_argument("--abrir-teste", action="store_true",
                        help="usa o conjunto de teste. Só pode ser feito uma vez, depois de o grupo confirmar o critério")
    args = parser.parse_args(argumentos)
    configurar_logs()
    try:
        texto = executar(args.abrir_teste)
    except (ErroComparacao, ValueError) as erro:
        logger.error("%s", erro)
        raise SystemExit(1) from erro
    print(texto)


if __name__ == "__main__":
    main()
