"""Função fitness: PR-AUC na validação cruzada, com desconto por pergunta usada.

    fitness = PR-AUC média - penalidade * (perguntas usadas / total de perguntas)

A PR-AUC não depende do limiar, que continua sendo escolhido depois, na validação,
para atingir o recall-alvo. O fitness usa apenas o conjunto de treino.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from src.config import FEATURES, RANDOM_STATE
from src.genetico.modelos import construir_modelo

# Com 0,01, retirar uma pergunta compensa se a PR-AUC cair menos de 0,01 / 21 = 0,0005
PENALIDADE_PADRAO = 0.01


class AvaliadorCV:
    """Avalia um candidato sempre nas mesmas dobras e guarda os resultados já calculados."""

    def __init__(self, modelo: str, X: pd.DataFrame, y: pd.Series,
                 penalidade: float = PENALIDADE_PADRAO, dobras: int = 3):
        self.modelo, self.X, self.y = modelo, X, y
        self.penalidade = penalidade
        separador = StratifiedKFold(n_splits=dobras, shuffle=True, random_state=RANDOM_STATE)
        self.dobras = list(separador.split(X, y))
        self.treinados = 0
        self._cache: dict = {}

    def __call__(self, parametros: dict, features: list[str] | None = None) -> tuple[float, dict]:
        features = list(FEATURES) if features is None else list(features)
        chave = (tuple(sorted(parametros.items())), tuple(features))
        if chave not in self._cache:
            self._cache[chave] = self._calcular(parametros, features)
            self.treinados += 1
        fitness, detalhes = self._cache[chave]
        return fitness, dict(detalhes)

    def _calcular(self, parametros: dict, features: list[str]) -> tuple[float, dict]:
        X = self.X[features]
        notas = []
        for treino, validacao in self.dobras:
            modelo = construir_modelo(self.modelo, parametros, features)
            modelo.fit(X.iloc[treino], self.y.iloc[treino])
            proba = modelo.predict_proba(X.iloc[validacao])[:, 1]
            notas.append(average_precision_score(self.y.iloc[validacao], proba))
        pr_auc = float(np.mean(notas))
        fitness = pr_auc - self.penalidade * len(features) / len(FEATURES)
        return fitness, {"pr_auc_cv": pr_auc, "n_perguntas": len(features)}
