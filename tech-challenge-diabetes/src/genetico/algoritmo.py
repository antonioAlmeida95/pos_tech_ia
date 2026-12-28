"""Laço evolutivo e busca aleatória de referência.

As duas buscas recebem o mesmo orçamento de avaliações. Como avaliar um indivíduo
(treinar modelos) é o que custa caro, essa é a única comparação justa entre elas.
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.genetico.genes import Espaco, Individuo
from src.genetico.operadores import cruzamento, mutacao, selecao_torneio

logger = logging.getLogger(__name__)

# Recebe hiperparâmetros e features; devolve o fitness e os detalhes do cálculo
Avaliador = Callable[[dict, list[str] | None], tuple[float, dict]]


@dataclass(frozen=True)
class ConfigAG:
    """Configuração de um experimento."""
    nome: str
    populacao: int = 20
    avaliacoes: int = 200
    taxa_cruzamento: float = 0.9
    taxa_mutacao: float = 0.15
    intensidade_mutacao: float = 0.15
    torneio: int = 3
    elite: int = 2
    semente: int = 42

    def __post_init__(self):
        if not 0 <= self.elite < self.populacao:
            raise ValueError("elite deve ser menor que a população")
        if self.avaliacoes < self.populacao:
            raise ValueError("avaliacoes deve cobrir ao menos a população inicial")
        if self.torneio < 1:
            raise ValueError("torneio deve ser ao menos 1")
        for taxa in (self.taxa_cruzamento, self.taxa_mutacao):
            if not 0 <= taxa <= 1:
                raise ValueError("As taxas devem estar entre 0 e 1")


@dataclass
class Resultado:
    """Melhor indivíduo encontrado e o caminho até ele."""
    melhor: Individuo
    historico: list[dict] = field(default_factory=list)
    segundos: float = 0.0


def _avaliar(individuos: list[Individuo], espaco: Espaco, avaliador: Avaliador) -> None:
    for individuo in individuos:
        individuo.fitness, individuo.detalhes = avaliador(*espaco.decodificar(individuo))


def _registrar(historico: list[dict], geracao: int, avaliacoes: int,
               populacao: list[Individuo], melhor: Individuo) -> None:
    notas = np.array([ind.fitness for ind in populacao])
    linha = {"geracao": geracao, "avaliacoes": avaliacoes, "melhor": float(melhor.fitness),
             "media": float(notas.mean()), "pior": float(notas.min()), **melhor.detalhes}
    historico.append(linha)
    logger.info("Geração %d concluída", geracao, extra={"dados": linha})


def executar_ag(espaco: Espaco, avaliador: Avaliador, config: ConfigAG) -> Resultado:
    """Evolui a população até gastar o orçamento de avaliações."""
    rng = np.random.default_rng(config.semente)
    inicio = time.perf_counter()
    historico: list[dict] = []

    populacao = [espaco.sortear(rng) for _ in range(config.populacao)]
    _avaliar(populacao, espaco, avaliador)
    usadas, geracao = len(populacao), 0
    melhor = max(populacao, key=lambda ind: ind.fitness)
    _registrar(historico, geracao, usadas, populacao, melhor)

    while usadas < config.avaliacoes:
        geracao += 1
        elite = sorted(populacao, key=lambda ind: ind.fitness, reverse=True)[:config.elite]
        # A última geração pode ser menor, para não ultrapassar o orçamento
        n_filhos = min(config.populacao - config.elite, config.avaliacoes - usadas)
        filhos = []
        for _ in range(n_filhos):
            pai = selecao_torneio(populacao, config.torneio, rng)
            mae = selecao_torneio(populacao, config.torneio, rng)
            filho = cruzamento(pai, mae, config.taxa_cruzamento, espaco, rng)
            filhos.append(mutacao(filho, config.taxa_mutacao, config.intensidade_mutacao, espaco, rng))
        _avaliar(filhos, espaco, avaliador)
        usadas += n_filhos
        populacao = elite + filhos
        melhor = max([melhor, *populacao], key=lambda ind: ind.fitness)
        _registrar(historico, geracao, usadas, populacao, melhor)

    return Resultado(melhor, historico, time.perf_counter() - inicio)


def executar_busca_aleatoria(espaco: Espaco, avaliador: Avaliador, avaliacoes: int,
                             semente: int = 42, lote: int = 20) -> Resultado:
    """Sorteia indivíduos independentes: a referência que o AG precisa superar."""
    rng = np.random.default_rng(semente)
    inicio = time.perf_counter()
    historico: list[dict] = []
    melhor, usadas = None, 0
    while usadas < avaliacoes:
        sorteados = [espaco.sortear(rng) for _ in range(min(lote, avaliacoes - usadas))]
        _avaliar(sorteados, espaco, avaliador)
        usadas += len(sorteados)
        candidatos = sorteados if melhor is None else [melhor, *sorteados]
        melhor = max(candidatos, key=lambda ind: ind.fitness)
        _registrar(historico, len(historico), usadas, sorteados, melhor)
    return Resultado(melhor, historico, time.perf_counter() - inicio)
