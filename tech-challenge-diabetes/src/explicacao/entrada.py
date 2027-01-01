"""Dados que a LLM recebe: tudo já calculado, para que ela só precise explicar."""
from typing import Literal

import numpy as np
import pandas as pd
import xgboost as xgb
from pydantic import BaseModel

from src.explicacao.rotulos import NOMES, descrever, observar

MAX_AUMENTAM, MAX_REDUZEM = 5, 3
PARTICIPACAO_MINIMA = 0.03      # fatores abaixo disso não mudam a leitura do caso
MARGEM_LIMIAR = 0.05            # distância do limiar que caracteriza um caso limítrofe


class Fator(BaseModel):
    codigo: str
    nome: str
    valor: str
    peso: Literal["forte", "moderado", "leve"]
    observacao: str | None = None


class EntradaExplicacao(BaseModel):
    score: float
    limiar: float
    sinalizado: bool
    caso_limitrofe: bool
    fatores_aumentam: list[Fator]
    fatores_reduzem: list[Fator]


def _peso(participacao: float) -> str:
    if participacao >= 0.15:
        return "forte"
    return "moderado" if participacao >= 0.07 else "leve"


class Triagem:
    """Modelo treinado, limiar e perguntas: tudo o que é preciso para avaliar um paciente."""

    def __init__(self, modelo: xgb.XGBClassifier, limiar: float, features: list[str]):
        if not isinstance(modelo, xgb.XGBClassifier):
            raise TypeError("As explicações usam o SHAP do XGBoost e não aceitam outros modelos")
        self.modelo, self.limiar, self.features = modelo, float(limiar), list(features)

    def contribuicoes(self, X: pd.DataFrame) -> np.ndarray:
        """Valores SHAP por paciente e feature, iguais aos do shap.TreeExplainer."""
        matriz = xgb.DMatrix(X[self.features])
        return self.modelo.get_booster().predict(matriz, pred_contribs=True)[:, :-1]

    def avaliar(self, paciente: dict) -> EntradaExplicacao:
        """Calcula score, decisão e principais fatores de um paciente."""
        faltam = [f for f in self.features if f not in paciente]
        if faltam:
            raise ValueError(f"Faltam respostas: {', '.join(faltam)}")
        X = pd.DataFrame([{f: int(paciente[f]) for f in self.features}])
        score = float(self.modelo.predict_proba(X)[0, 1])
        shap = self.contribuicoes(X)[0]
        participacao = np.abs(shap) / max(np.abs(shap).sum(), 1e-12)

        aumentam, reduzem = [], []
        for i in np.argsort(-participacao):
            if participacao[i] < PARTICIPACAO_MINIMA:
                break
            codigo = self.features[i]
            fator = Fator(codigo=codigo, nome=NOMES[codigo], valor=descrever(codigo, paciente[codigo]),
                          peso=_peso(participacao[i]), observacao=observar(codigo, paciente[codigo]))
            (aumentam if shap[i] > 0 else reduzem).append(fator)
        return EntradaExplicacao(
            score=round(score, 2), limiar=round(self.limiar, 2),
            sinalizado=score >= self.limiar,      # decisão com os valores sem arredondar
            caso_limitrofe=abs(score - self.limiar) < MARGEM_LIMIAR,
            fatores_aumentam=aumentam[:MAX_AUMENTAM], fatores_reduzem=reduzem[:MAX_REDUZEM])
