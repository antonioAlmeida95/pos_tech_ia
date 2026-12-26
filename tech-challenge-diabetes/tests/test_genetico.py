"""Testes da codificação, dos operadores e do laço evolutivo, sem treinar modelos."""
import numpy as np
import pytest

from src.genetico.algoritmo import ConfigAG, executar_ag, executar_busca_aleatoria
from src.genetico.genes import Espaco, Gene, Individuo
from src.genetico.operadores import cruzamento, mutacao, selecao_torneio

ESPACO = Espaco(
    genes=(Gene("a", 1, 9, "inteiro"), Gene("b", 0.01, 1.0, "log"), Gene("c", -1.0, 1.0)),
    features=tuple("abcdefghij"), minimo_features=3)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def fitness_conhecido(parametros, features):
    """Ótimo em c = 0,5 e só as features a, b e c ligadas."""
    acertos = sum((f in features) == (f in "abc") for f in "abcdefghij")
    return acertos / 10 - (parametros["c"] - 0.5) ** 2, {"n": len(features)}


@pytest.mark.parametrize("gene, meio", [
    (Gene("x", 1, 9, "inteiro"), 5), (Gene("x", 0.01, 1.0, "log"), 0.1), (Gene("x", -1.0, 1.0), 0.0)])
def test_decodificacao_respeita_limites_e_escala(gene, meio):
    assert gene.decodificar(0) == pytest.approx(gene.minimo)
    assert gene.decodificar(1) == pytest.approx(gene.maximo)
    assert gene.decodificar(0.5) == pytest.approx(meio)


@pytest.mark.parametrize("limites", [(5, 1, "real"), (0, 1, "log"), (0, 1, "outro")])
def test_gene_invalido_e_recusado(limites):
    with pytest.raises(ValueError):
        Gene("x", *limites)


def test_sorteio_gera_individuos_validos(rng):
    for _ in range(200):
        ind = ESPACO.sortear(rng)
        assert ((ind.genes >= 0) & (ind.genes <= 1)).all()
        assert ind.mascara.sum() >= ESPACO.minimo_features


def test_torneio_com_toda_a_populacao_escolhe_o_melhor(rng):
    populacao = [Individuo(np.zeros(3), fitness=f) for f in (0.1, 0.9, 0.5)]
    assert selecao_torneio(populacao, 3, rng).fitness == 0.9


def test_cruzamento_fica_entre_os_pais_e_nao_os_altera(rng):
    pai = Individuo(np.zeros(3), np.array([True] * 5 + [False] * 5))
    mae = Individuo(np.ones(3), np.array([True] * 5 + [False] * 5))
    filho = cruzamento(pai, mae, 1.0, ESPACO, rng)
    assert ((filho.genes > 0) & (filho.genes < 1)).all()
    assert (filho.mascara == pai.mascara).all()     # os pais concordam em todas as posições
    assert (pai.genes == 0).all() and (mae.genes == 1).all()


def test_sem_cruzamento_o_filho_e_copia_independente(rng):
    pai, mae = ESPACO.sortear(rng), ESPACO.sortear(rng)
    filho = cruzamento(pai, mae, 0.0, ESPACO, rng)
    assert (filho.genes == pai.genes).all() and (filho.mascara == pai.mascara).all()
    assert filho.genes is not pai.genes and filho.mascara is not pai.mascara


def test_mutacao_zero_preserva_e_mutacao_total_respeita_limites(rng):
    original = ESPACO.sortear(rng)
    igual = mutacao(original, 0.0, 0.5, ESPACO, rng)
    assert (igual.genes == original.genes).all() and (igual.mascara == original.mascara).all()

    todas = Individuo(np.full(3, 0.5), np.ones(10, dtype=bool))
    mutado = mutacao(todas, 1.0, 5.0, ESPACO, rng)
    assert ((mutado.genes >= 0) & (mutado.genes <= 1)).all()
    assert mutado.mascara.sum() == ESPACO.minimo_features   # todas desligadas, depois reparadas


def test_ag_encontra_o_otimo_conhecido():
    resultado = executar_ag(ESPACO, fitness_conhecido, ConfigAG("t", populacao=20, avaliacoes=600))
    parametros, features = ESPACO.decodificar(resultado.melhor)
    assert features == ["a", "b", "c"]
    assert parametros["c"] == pytest.approx(0.5, abs=0.1)


def test_ag_nunca_piora_e_respeita_o_orcamento():
    chamadas = []

    def contador(parametros, features):
        chamadas.append(1)
        return fitness_conhecido(parametros, features)

    resultado = executar_ag(ESPACO, contador, ConfigAG("t", populacao=10, avaliacoes=55))
    melhores = [g["melhor"] for g in resultado.historico]
    assert melhores == sorted(melhores)
    assert len(chamadas) == 55 == resultado.historico[-1]["avaliacoes"]


def test_mesma_semente_mesmo_resultado():
    config = ConfigAG("t", populacao=10, avaliacoes=50, semente=7)
    a = executar_ag(ESPACO, fitness_conhecido, config)
    b = executar_ag(ESPACO, fitness_conhecido, config)
    assert a.historico == b.historico


def test_busca_aleatoria_usa_o_orcamento_exato():
    resultado = executar_busca_aleatoria(ESPACO, fitness_conhecido, avaliacoes=33, lote=10)
    assert resultado.historico[-1]["avaliacoes"] == 33


@pytest.mark.parametrize("campos", [
    {"elite": 10, "populacao": 10}, {"avaliacoes": 5}, {"taxa_mutacao": 1.5}, {"torneio": 0}])
def test_configuracao_invalida_e_recusada(campos):
    with pytest.raises(ValueError):
        ConfigAG("t", **campos)


def test_sem_selecao_de_features_a_mascara_nao_existe(rng):
    espaco = Espaco(ESPACO.genes)
    ind = mutacao(cruzamento(espaco.sortear(rng), espaco.sortear(rng), 1.0, espaco, rng), 1.0, 0.1, espaco, rng)
    assert ind.mascara is None and espaco.decodificar(ind)[1] is None
