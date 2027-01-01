"""Testes da comparação final, com dados sintéticos. O conjunto de teste real nunca é usado aqui."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import comparacao_final as f
from src.comparar import PLANEJADAS
from src.config import ALVO_ORIGINAL, BINARIAS, CONTINUAS, FEATURES, ORDINAIS
from src.explicacao.entrada import Triagem
from src.genetico.modelos import parametros_fase1

OTIMIZADAS = [x for x in FEATURES if x not in ("Fruits", "MentHlth")]


@pytest.fixture(scope="module")
def dados():
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({**{c: rng.integers(0, 2, n) for c in BINARIAS}, **{c: rng.integers(1, 6, n) for c in ORDINAIS},
                       **{c: rng.integers(15, 60, n) for c in CONTINUAS}})
    df["Income"] = rng.integers(1, 9, n)
    risco = df["HighBP"] + df["GenHlth"] / 5 + df["BMI"] / 60 + rng.normal(0, 0.3, n)
    df[ALVO_ORIGINAL] = np.where(risco > 1.9, 2, 0)
    return df


def experimento(modelo, config, semente, fitness):
    parametros = {**parametros_fase1(modelo, 4.0), **({"n_estimators": 30} if modelo != "regressao_logistica" else {})}
    features = OTIMIZADAS if modelo == "xgboost" else list(FEATURES)
    return {"modelo": modelo, "config": {"nome": config, "semente": semente, "avaliacoes": 200},
            "penalidade": 0.01, "amostra": 1.0, "referencia_fase1": {"parametros": parametros},
            "melhor": {"parametros": parametros, "features": features, "fitness": fitness}}


@pytest.fixture
def ambiente(tmp_path, dados, monkeypatch):
    """Todos os experimentos planejados, com o maior fitness em refinamento s1."""
    monkeypatch.setattr(f, "carregar_dados", lambda: dados)
    (tmp_path / "exp").mkdir()
    for i, (modelo, config, semente) in enumerate(PLANEJADAS):
        fitness = {("refinamento", 1): 0.9, ("aleatoria", 1): 0.95}.get((config, semente), 0.5)
        (tmp_path / "exp" / f"{i}.json").write_text(json.dumps(experimento(modelo, config, semente, fitness)), encoding="utf-8")
    return tmp_path


def rodar(pasta, abrir):
    return f.executar(abrir, pasta / "exp", pasta / "saida", reamostragens=20)


def test_ensaio_nao_toca_no_teste_e_nao_grava(ambiente, monkeypatch):
    original = f.separar_conjuntos

    def sem_teste(df):
        X_tr, X_val, _, y_tr, y_val, _ = original(df)
        return X_tr, X_val, None, y_tr, y_val, None      # qualquer uso do teste falharia

    monkeypatch.setattr(f, "separar_conjuntos", sem_teste)
    texto = rodar(ambiente, abrir=False)
    assert "ENSAIO NA VALIDAÇÃO" in texto
    assert not (ambiente / "saida").exists()


def test_definitivo_usa_o_teste_uma_unica_vez(ambiente, dados):
    texto = rodar(ambiente, abrir=True)
    salvo = json.loads((ambiente / "saida" / "comparacao_final.json").read_text(encoding="utf-8"))
    X_test = f.separar_conjuntos(f.preparar_dados(dados))[2]
    assert salvo["conjunto"] == "teste" and salvo["pacientes"] == len(X_test)
    assert "ENSAIO" not in texto
    # Maior fitness do AG; a busca aleatória, com 0,95, não concorre
    assert (salvo["escolhido"]["config"], salvo["escolhido"]["semente"]) == ("refinamento", 1)
    assert len(salvo["modelos"]) == 6 and len(salvo["subgrupos"]) == 5
    with pytest.raises(f.ErroComparacao, match="já foi aberto"):
        rodar(ambiente, abrir=True)


def test_modelo_salvo_serve_para_as_explicacoes(ambiente, dados):
    rodar(ambiente, abrir=True)
    triagem = Triagem(**joblib.load(ambiente / "saida" / "modelo_fase2.joblib"))
    assert triagem.features == OTIMIZADAS
    assert 0 <= triagem.avaliar(dados.iloc[0].to_dict()).score <= 1


def test_definitivo_exige_todos_os_experimentos(ambiente):
    (ambiente / "exp" / "0.json").unlink()
    with pytest.raises(f.ErroComparacao, match="ainda não concluídos"):
        rodar(ambiente, abrir=True)
    assert rodar(ambiente, abrir=False)                 # o ensaio pode ser feito antes


def test_diferenca_pareada():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    bom, ruim = ({"proba": np.clip(y * 0.5 + rng.random(800) * r, 0, 1), "limiar": 0.5} for r in (0.6, 1.5))
    assert all(v == 0 for d in f.comparar_pareado(y, bom, bom, 20).values() for v in d.values())
    assert f.comparar_pareado(y, ruim, bom, 50)["pr_auc"]["inferior"] > 0


def test_medidas_por_mil(ambiente, dados):
    class Fixo:
        def predict_proba(self, X):
            return np.column_stack([1 - X["p"], X["p"]])

    X = pd.DataFrame({"p": [0.9, 0.9, 0.1, 0.1]})
    m = f.avaliar({"modelo": Fixo(), "features": ["p"], "limiar": 0.5}, X, pd.Series([1, 0, 1, 0]))
    assert (m["recall"], m["precisao"], m["alarmes_falsos_por_1000"], m["perdidos_por_1000"]) == (0.5, 0.5, 250, 250)
