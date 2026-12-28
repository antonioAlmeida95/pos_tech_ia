"""Codificação genética: como um conjunto de hiperparâmetros vira um indivíduo.

Cada hiperparâmetro é um gene com valor normalizado em [0, 1]. Assim, cruzamento e
mutação funcionam igual para todos, seja qual for a escala original. A conversão
para o valor real acontece só na decodificação.

A seleção de perguntas é um segundo cromossomo, opcional: um vetor booleano com uma
posição por feature (True = a pergunta entra no questionário).
"""
from dataclasses import dataclass, field

import numpy as np

TIPOS = ("inteiro", "real", "log")


@dataclass(frozen=True)
class Gene:
    """Um hiperparâmetro e seus limites. Use "log" para valores que variam em ordens de grandeza."""
    nome: str
    minimo: float
    maximo: float
    tipo: str = "real"

    def __post_init__(self):
        if self.tipo not in TIPOS:
            raise ValueError(f"Tipo de gene desconhecido: {self.tipo}")
        if self.minimo >= self.maximo:
            raise ValueError(f"Limites inválidos para o gene {self.nome}")
        if self.tipo == "log" and self.minimo <= 0:
            raise ValueError(f"O gene {self.nome} é log e exige mínimo positivo")

    def decodificar(self, valor: float):
        """Converte o valor normalizado para o valor real do hiperparâmetro."""
        if self.tipo == "log":
            return float(self.minimo * (self.maximo / self.minimo) ** valor)
        real = self.minimo + (self.maximo - self.minimo) * valor
        return int(round(real)) if self.tipo == "inteiro" else float(real)


@dataclass
class Individuo:
    """Uma solução candidata."""
    genes: np.ndarray
    mascara: np.ndarray | None = None
    fitness: float | None = None
    detalhes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Espaco:
    """Espaço de busca: os genes e, se houver, as features que podem ser desligadas."""
    genes: tuple[Gene, ...]
    features: tuple[str, ...] = ()
    minimo_features: int = 5

    def __post_init__(self):
        if self.features and not 1 <= self.minimo_features <= len(self.features):
            raise ValueError("minimo_features deve estar entre 1 e o total de features")

    @property
    def seleciona_features(self) -> bool:
        return bool(self.features)

    def sortear(self, rng: np.random.Generator) -> Individuo:
        """Cria um indivíduo aleatório."""
        mascara = None
        if self.seleciona_features:
            # A proporção também é sorteada, para a população começar com questionários
            # de tamanhos variados, e não todos com cerca de metade das perguntas
            mascara = rng.random(len(self.features)) < rng.uniform(0.3, 1.0)
            mascara = self.reparar(mascara, rng)
        return Individuo(rng.random(len(self.genes)), mascara)

    def reparar(self, mascara: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Religa features ao acaso até atingir o mínimo."""
        mascara = mascara.copy()
        faltam = self.minimo_features - int(mascara.sum())
        if faltam > 0:
            mascara[rng.choice(np.flatnonzero(~mascara), size=faltam, replace=False)] = True
        return mascara

    def decodificar(self, individuo: Individuo) -> tuple[dict, list[str] | None]:
        """Devolve os hiperparâmetros e as features escolhidas (None = todas)."""
        parametros = {g.nome: g.decodificar(v) for g, v in zip(self.genes, individuo.genes)}
        if individuo.mascara is None:
            return parametros, None
        return parametros, [f for f, usa in zip(self.features, individuo.mascara) if usa]
