"""Operadores genéticos: seleção, cruzamento e mutação."""
import numpy as np

from src.genetico.genes import Espaco, Individuo


def selecao_torneio(populacao: list[Individuo], tamanho: int, rng: np.random.Generator) -> Individuo:
    """Sorteia `tamanho` indivíduos e devolve o de maior fitness."""
    sorteados = rng.choice(len(populacao), size=min(tamanho, len(populacao)), replace=False)
    return max((populacao[i] for i in sorteados), key=lambda ind: ind.fitness)


def cruzamento(pai: Individuo, mae: Individuo, taxa: float, espaco: Espaco,
               rng: np.random.Generator) -> Individuo:
    """Gera um filho; com probabilidade 1 - taxa, ele é uma cópia do pai.

    Hiperparâmetros: média ponderada dos pais, com peso sorteado por gene.
    Perguntas: cada uma é herdada de um dos pais, ao acaso.
    """
    if rng.random() >= taxa:
        return Individuo(pai.genes.copy(), None if pai.mascara is None else pai.mascara.copy())
    peso = rng.random(len(pai.genes))
    genes = peso * pai.genes + (1 - peso) * mae.genes
    mascara = None
    if pai.mascara is not None:
        do_pai = rng.random(len(pai.mascara)) < 0.5
        mascara = espaco.reparar(np.where(do_pai, pai.mascara, mae.mascara), rng)
    return Individuo(genes, mascara)


def mutacao(individuo: Individuo, taxa: float, intensidade: float, espaco: Espaco,
            rng: np.random.Generator) -> Individuo:
    """Altera cada posição com probabilidade `taxa`.

    Hiperparâmetros: soma ruído gaussiano de desvio `intensidade`, limitado a [0, 1].
    Perguntas: liga ou desliga.
    """
    sorteio = rng.random(len(individuo.genes)) < taxa
    ruido = rng.normal(0, intensidade, len(individuo.genes))
    genes = np.clip(individuo.genes + sorteio * ruido, 0, 1)
    mascara = None
    if individuo.mascara is not None:
        trocar = rng.random(len(individuo.mascara)) < taxa
        mascara = espaco.reparar(individuo.mascara ^ trocar, rng)
    return Individuo(genes, mascara)
