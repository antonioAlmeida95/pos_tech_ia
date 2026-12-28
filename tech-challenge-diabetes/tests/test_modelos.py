"""Testes do pré-processamento, do fitness e do logging, com dados sintéticos pequenos."""
import json
import logging

import numpy as np
import pandas as pd
import pytest

from src import otimizar
from src.config import ALVO, ALVO_ORIGINAL, BINARIAS, CONTINUAS, FEATURES, IMC_MAXIMO, ORDINAIS
from src.genetico.fitness import AvaliadorCV
from src.genetico.modelos import MODELOS, criar_espaco, parametros_fase1
from src.logs import configurar_logs
from src.preprocessing import preparar_dados, separar_conjuntos


@pytest.fixture(scope="module")
def dados():
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame({
        **{c: rng.integers(0, 2, n) for c in BINARIAS},
        **{c: rng.integers(1, 6, n) for c in ORDINAIS},
        **{c: rng.integers(15, 90, n) for c in CONTINUAS},
    })
    risco = df["HighBP"] + df["GenHlth"] / 5 + df["BMI"] / 90 + rng.normal(0, 0.3, n)
    df[ALVO_ORIGINAL] = np.select([risco > 2.0, risco > 1.9], [2, 1], 0)
    return df


def test_preparar_dados(dados):
    pronto = preparar_dados(pd.concat([dados, dados.head(10)]))
    assert not pronto.duplicated().any()
    assert pronto["BMI"].max() <= IMC_MAXIMO
    assert (pronto[ALVO] == (pronto[ALVO_ORIGINAL] == 2)).all()     # pré-diabetes conta como negativo


def test_conjuntos_nao_se_sobrepoem_e_mantem_a_proporcao(dados):
    X_tr, X_val, X_te, y_tr, y_val, y_te = separar_conjuntos(preparar_dados(dados))
    indices = [set(X.index) for X in (X_tr, X_val, X_te)]
    assert not (indices[0] & indices[1] or indices[0] & indices[2] or indices[1] & indices[2])
    assert max(y.mean() for y in (y_tr, y_val, y_te)) - min(y.mean() for y in (y_tr, y_val, y_te)) < 0.02


@pytest.mark.parametrize("modelo", MODELOS)
def test_cada_modelo_e_avaliado_com_genes_e_com_a_referencia(dados, modelo):
    df = preparar_dados(dados)
    avaliador = AvaliadorCV(modelo, df[FEATURES], df[ALVO])
    espaco = criar_espaco(modelo)
    fitness, detalhes = avaliador(*espaco.decodificar(espaco.sortear(np.random.default_rng(1))))
    assert df[ALVO].mean() < detalhes["pr_auc_cv"] <= 1      # melhor que o acaso
    _, referencia = avaliador(parametros_fase1(modelo, 5.0))
    assert referencia["n_perguntas"] == len(FEATURES)


def test_penalidade_e_cache(dados):
    df = preparar_dados(dados)
    avaliador = AvaliadorCV("regressao_logistica", df[FEATURES], df[ALVO], penalidade=0.21)
    parametros = {"C": 1.0, "peso_positivos": 1.0}
    fitness, detalhes = avaliador(parametros, ["HighBP", "BMI"])
    assert fitness == pytest.approx(detalhes["pr_auc_cv"] - 0.02)
    avaliador(parametros, ["HighBP", "BMI"])
    assert avaliador.treinados == 1


def test_so_o_xgboost_seleciona_perguntas_por_padrao():
    assert [m for m in MODELOS if criar_espaco(m).seleciona_features] == ["xgboost"]


def test_log_em_arquivo_e_json_valido(tmp_path):
    arquivo = tmp_path / "log.jsonl"
    configurar_logs(arquivo)
    logging.getLogger("src.teste").info("Geração %d", 3, extra={"dados": {"melhor": 0.44}})
    configurar_logs()                                       # fecha o arquivo
    linha = json.loads(arquivo.read_text(encoding="utf-8"))
    assert linha["mensagem"] == "Geração 3" and linha["melhor"] == 0.44


def test_experimento_completo_salva_resultado_e_log(dados, tmp_path, monkeypatch):
    monkeypatch.setattr(otimizar, "carregar_dados", lambda: dados)
    monkeypatch.setattr(otimizar, "PASTA_EXPERIMENTOS", tmp_path / "experimentos")
    monkeypatch.setattr(otimizar, "PASTA_LOGS", tmp_path / "logs")
    otimizar.main(["--modelo", "regressao_logistica", "--config", "rapido"])
    configurar_logs()
    salvo = json.loads((tmp_path / "experimentos/regressao_logistica_rapido_s42.json").read_text(encoding="utf-8"))
    assert salvo["historico"][-1]["avaliacoes"] == 20
    assert salvo["melhor"]["validacao"]["recall"] >= 0.90
    log = (tmp_path / "logs/regressao_logistica_rapido_s42.jsonl").read_text(encoding="utf-8")
    assert "Início do experimento" in log and "Experimento salvo" in log
