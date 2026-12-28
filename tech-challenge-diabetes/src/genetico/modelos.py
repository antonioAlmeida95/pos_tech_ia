"""Espaço de busca, construção e referência da Fase 1 de cada modelo otimizado."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import BINARIAS, FEATURES, RANDOM_STATE
from src.genetico.genes import Espaco, Gene

MODELOS = ("xgboost", "random_forest", "regressao_logistica")

# Peso da classe positiva: 1 = sem compensação; 5,55 = balanceado, como na Fase 1
GENE_PESO = Gene("peso_positivos", 1.0, 8.0, "log")

GENES = {
    "xgboost": (
        Gene("n_estimators", 100, 600, "inteiro"),
        Gene("learning_rate", 0.01, 0.2, "log"),
        Gene("max_depth", 2, 8, "inteiro"),
        Gene("min_child_weight", 1, 50, "log"),
        Gene("subsample", 0.5, 1.0),
        Gene("colsample_bytree", 0.4, 1.0),
        Gene("reg_lambda", 0.1, 30, "log"),
        Gene("gamma", 0.0, 5.0),
        GENE_PESO,
    ),
    "random_forest": (
        Gene("n_estimators", 100, 300, "inteiro"),
        Gene("max_depth", 4, 20, "inteiro"),
        Gene("min_samples_leaf", 1, 100, "inteiro"),
        Gene("max_features", 0.1, 1.0),
        GENE_PESO,
    ),
    "regressao_logistica": (
        Gene("C", 0.0001, 100, "log"),
        GENE_PESO,
    ),
}


def criar_espaco(modelo: str, selecionar_features: bool | None = None) -> Espaco:
    """Espaço de busca do modelo. Por padrão, só o XGBoost seleciona perguntas."""
    if modelo not in GENES:
        raise ValueError(f"Modelo desconhecido: {modelo}. Opções: {', '.join(MODELOS)}")
    if selecionar_features is None:
        selecionar_features = modelo == "xgboost"
    return Espaco(GENES[modelo], tuple(FEATURES) if selecionar_features else ())


def parametros_fase1(modelo: str, peso_balanceado: float) -> dict:
    """Hiperparâmetros usados na Fase 1; no XGBoost, os encontrados pela busca aleatória."""
    parametros = {
        "xgboost": {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 6,
                    "min_child_weight": 5, "subsample": 1.0, "colsample_bytree": 0.85},
        "random_forest": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 20,
                          "max_features": "sqrt"},
        "regressao_logistica": {"C": 1.0},
    }[modelo]
    return {**parametros, "peso_positivos": peso_balanceado}


def construir_modelo(modelo: str, parametros: dict, features: list[str]):
    """Cria o modelo, ainda não treinado, para as features indicadas."""
    parametros = dict(parametros)
    peso = parametros.pop("peso_positivos")
    if modelo == "xgboost":
        return XGBClassifier(**parametros, scale_pos_weight=peso, eval_metric="logloss",
                             n_jobs=-1, random_state=RANDOM_STATE)
    if modelo == "random_forest":
        return RandomForestClassifier(**parametros, class_weight={0: 1.0, 1: peso},
                                      n_jobs=-1, random_state=RANDOM_STATE)
    if modelo == "regressao_logistica":
        # Mesmo tratamento da Fase 1, restrito às features escolhidas
        prep = ColumnTransformer([
            ("escala", StandardScaler(), [f for f in features if f not in BINARIAS]),
            ("binarias", "passthrough", [f for f in features if f in BINARIAS]),
        ])
        return Pipeline([("prep", prep), ("modelo", LogisticRegression(
            **parametros, max_iter=1000, class_weight={0: 1.0, 1: peso}))])
    raise ValueError(f"Modelo desconhecido: {modelo}")
