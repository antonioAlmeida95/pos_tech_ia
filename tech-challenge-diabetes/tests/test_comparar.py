"""Testes da comparação, com experimentos fictícios de valores conhecidos."""
import json

import pytest

from src import comparar as c
from src.config import FEATURES


def experimento(config="equilibrado", semente=42, fitness=0.42, modelo="xgboost", retirar=(), **outros):
    features = [f for f in FEATURES if f not in retirar]
    val = {"pr_auc": 0.44, "precisao": 0.266, "alarmes_falsos_por_1000": 377.0}
    return {
        "modelo": modelo, "config": {"nome": config, "avaliacoes": 40, "semente": semente},
        "penalidade": 0.01, "amostra": 1.0, "segundos": 120.0,
        "referencia_fase1": {"fitness": 0.41, "pr_auc_cv": 0.42, "n_perguntas": 21, "validacao": val},
        "melhor": {"parametros": {"max_depth": 5, "gamma": 1.5}, "features": features, "fitness": fitness,
                   "pr_auc_cv": 0.43, "n_perguntas": len(features), "validacao": val},
        "historico": [{"avaliacoes": 20, "melhor": fitness - 0.01}, {"avaliacoes": 40, "melhor": fitness}],
        **outros}


def salvar(pasta, *experimentos):
    pasta.mkdir(exist_ok=True)
    for i, e in enumerate(experimentos):
        (pasta / f"{i}.json").write_text(json.dumps(e), encoding="utf-8")


def test_resumo_calcula_media_e_desvio():
    resumo = c.resumir(c.tabela_execucoes([experimento(semente=1, fitness=0.40), experimento(semente=2, fitness=0.44)]))
    linha = resumo.loc[("xgboost", "equilibrado")]
    assert linha[("sementes", "")] == 2
    assert linha[("fitness", "mean")] == pytest.approx(0.42)
    assert linha[("fitness", "std")] == pytest.approx(0.0282843, abs=1e-6)


def test_comparacao_com_aleatoria_usa_so_sementes_em_comum():
    execucoes = c.tabela_execucoes([
        experimento(semente=1, fitness=0.43), experimento(semente=2, fitness=0.40), experimento(semente=3, fitness=0.99),
        experimento("aleatoria", 1, 0.42), experimento("aleatoria", 2, 0.42)])
    [linha] = c.comparar_com_aleatoria(execucoes).to_dict("records")
    assert (linha["pares"], linha["vitorias"]) == (2, 1)
    assert linha["media"] == pytest.approx(-0.005)


def test_melhor_e_frequencia_ignoram_a_busca_aleatoria_e_outros_modelos():
    experimentos = [experimento(semente=1, fitness=0.42, retirar=["Fruits"]), experimento(semente=2, fitness=0.43),
                    experimento("aleatoria", 1, 0.50), experimento(modelo="random_forest", fitness=0.60)]
    assert c.melhor_do_ag(experimentos)["config"]["semente"] == 2
    frequencia = c.frequencia_perguntas(experimentos)
    assert frequencia["Fruits"] == 1 and frequencia["HighBP"] == 2


@pytest.mark.parametrize("diferenca", [{"penalidade": 0.02}, {"amostra": 0.3}])
def test_condicoes_diferentes_nao_sao_comparadas(diferenca):
    with pytest.raises(ValueError, match="não são comparáveis"):
        c.checar_comparaveis([experimento(), experimento(semente=1, **diferenca)])
    # Entre modelos diferentes, a amostra pode variar
    c.checar_comparaveis([experimento(), experimento(modelo="random_forest", **diferenca)])


def test_relatorio_completo(tmp_path):
    salvar(tmp_path / "exp", experimento(retirar=["Fruits"]), experimento(semente=1), experimento("aleatoria", fitness=0.415),
           experimento("rapido", fitness=0.9))
    texto = c.comparar(tmp_path / "exp", tmp_path / "comparacao.md", tmp_path / "figures")
    assert (tmp_path / "comparacao.md").read_text(encoding="utf-8") == texto
    assert "faltam 11 de 14" in texto and "rapido" not in texto
    assert "1 de 1" in texto and "0,4200 ± 0,0000" in texto
    for figura in ("fase2_evolucao_xgboost.png", "fase2_perguntas_mantidas.png"):
        assert f"figures/{figura}" in texto and (tmp_path / "figures" / figura).stat().st_size > 0


def test_pasta_vazia_e_informada(tmp_path):
    with pytest.raises(ValueError, match="Nenhum experimento"):
        c.comparar(tmp_path, tmp_path / "r.md", tmp_path)


def test_planejadas_sao_14():
    assert len(set(c.PLANEJADAS)) == 14
    assert c.faltantes([experimento()]) == [p for p in c.PLANEJADAS if p != ("xgboost", "equilibrado", 42)]
