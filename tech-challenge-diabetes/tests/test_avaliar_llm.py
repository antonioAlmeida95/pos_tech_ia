"""Testes da avaliação comparativa, com LLMs falsas de comportamento conhecido."""
import csv
import json

import numpy as np
import pytest

from src import avaliar_llm as a
from src.explicacao.adapters import ErroLLM, Resposta
from src.explicacao.prompts import EXEMPLO_ENTRADA, EXEMPLO_SAIDA, PROMPTS

BOA = EXEMPLO_SAIDA.model_dump_json()
RUIM = EXEMPLO_SAIDA.model_copy(update={"resumo": "O paciente tem diabetes, com 99 pontos."}).model_dump_json()


class LLMFalsa:
    def __init__(self, nome, responder=lambda mensagens: BOA, modelo="x1"):
        self.nome, self.modelo, self.responder, self.chamadas = nome, modelo, responder, 0

    def completar(self, mensagens):
        self.chamadas += 1
        return Resposta(texto=self.responder(mensagens), tokens_saida=10)


def so_acerta_com(prompt):
    return lambda mensagens: BOA if mensagens[0]["content"] == PROMPTS[prompt] else RUIM


@pytest.fixture
def pasta(tmp_path):
    casos = [{"id": f"c{i:02d}", "grupo": "alto", "diabetico": True, "entrada": EXEMPLO_ENTRADA.model_dump()}
             for i in range(1, 4)]
    a._gravar(tmp_path / "casos.json", casos)
    return tmp_path


@pytest.fixture
def completa(pasta):
    a.executar(LLMFalsa("llama", so_acerta_com("v3")), pasta)
    a.executar(LLMFalsa("gpt"), pasta)
    a.executar(LLMFalsa("claude"), pasta)
    return pasta


def preencher(pasta, avaliador, nota):
    """Preenche a planilha; `nota` recebe a LLM que escreveu o texto."""
    arquivo, gabarito = pasta / "notas" / f"{avaliador}.csv", a._ler(pasta / "gabarito.json")
    with open(arquivo, encoding="utf-8-sig", newline="") as f:
        linhas = list(csv.DictReader(f, delimiter=";"))
    for linha in linhas:
        linha.update({c: nota(gabarito[linha["id"]]["llm"]) for c in a.CRITERIOS})
    with open(arquivo, "w", encoding="cp1252", errors="replace", newline="") as f:      # como o Excel salva
        escritor = csv.DictWriter(f, linhas[0].keys(), delimiter=";")
        escritor.writeheader()
        escritor.writerows(linhas)


def test_selecao_respeita_grupos_e_inclui_erros_da_triagem():
    rng = np.random.default_rng(0)
    scores, diabetico = rng.random(5000), rng.integers(0, 2, 5000)
    casos = a.selecionar_casos(scores, diabetico, 0.3, excluir={0, 1, 2})
    assert len(casos) == len({p for _, p in casos}) == 30
    for grupo, (sim, nao) in a.COMPOSICAO.items():
        posicoes = [p for g, p in casos if g == grupo]
        assert diabetico[posicoes].sum() == sim and len(posicoes) == sim + nao
    assert all(scores[p] >= 0.3 for g, p in casos if g == "alto")
    assert all(scores[p] < 0.3 for g, p in casos if g == "baixo")
    assert casos == a.selecionar_casos(scores, diabetico, 0.3, excluir={0, 1, 2})


def test_casos_nao_sao_sobrescritos(pasta):
    with pytest.raises(a.ErroAvaliacao, match="já existe"):
        a.criar_casos(pasta)
    a.executar(LLMFalsa("llama"), pasta, limite=1)
    with pytest.raises(a.ErroAvaliacao, match="invalidaria"):
        a.criar_casos(pasta, refazer=True)


def test_execucao_interrompida_continua_de_onde_parou(pasta):
    respostas = [BOA] * 4

    def cair(_):
        if not respostas:
            raise ErroLLM("sem rede")
        return respostas.pop()

    with pytest.raises(a.ErroAvaliacao, match="Interrompido em 4 de 9"):
        a.executar(LLMFalsa("llama", cair), pasta)
    retomada = LLMFalsa("llama")
    assert len(a.executar(retomada, pasta)["respostas"]) == 9
    assert retomada.chamadas == 5


def test_outro_modelo_ou_protocolo_nao_se_mistura(completa, monkeypatch):
    with pytest.raises(a.ErroAvaliacao, match="outro modelo"):
        a.executar(LLMFalsa("llama", modelo="x2"), completa)
    monkeypatch.setitem(a.PROMPTS, "v1", "prompt alterado")
    with pytest.raises(a.ErroAvaliacao, match="não pode ser comparado"):
        a.montar_relatorio(completa)


def test_medidas_e_melhor_prompt(completa):
    llama, gpt = (a.carregar_resultados(completa)[n] for n in ("llama", "gpt"))
    assert a.melhor_prompt(llama) == "v3"
    assert a.melhor_prompt(gpt) == "v1"                 # empate: o mais simples
    m = a.medir(llama["respostas"])
    assert m["aprovadas_primeira"] == pytest.approx(1 / 3)
    assert m["problemas"] == {"afirma diagnóstico": 6, "número inventado": 6}


def test_planilha_exige_todas_as_llms(pasta):
    a.executar(LLMFalsa("llama"), pasta)
    with pytest.raises(a.ErroAvaliacao, match="gpt, claude"):
        a.criar_planilhas(["ana"], pasta)


def test_planilha_nao_revela_a_llm(completa):
    ana, bia = a.criar_planilhas(["ana", "bia"], completa)
    texto = ana.read_text(encoding="utf-8-sig").lower()
    assert not any(nome in texto for nome in ("llama", "gpt", "claude", "origem"))
    ordem = [[l["id"] for l in csv.DictReader(open(p, encoding="utf-8-sig"), delimiter=";")] for p in (ana, bia)]
    assert sorted(ordem[0]) == sorted(ordem[1]) and ordem[0] != ordem[1] and len(ordem[0]) == 9
    with pytest.raises(a.ErroAvaliacao, match="Já existe"):
        a.criar_planilhas(["ana"], completa)


def test_notas_viram_medias_por_llm(completa):
    a.criar_planilhas(["ana", "bia"], completa)
    preencher(completa, "ana", lambda llm: {"llama": 2, "gpt": 4, "claude": 4}[llm])
    preencher(completa, "bia", lambda llm: {"llama": 4, "gpt": 4, "claude": 5}[llm])
    notas = a.ler_notas(completa)
    resumo = a.resumir_notas(notas, a._ler(completa / "gabarito.json"))
    assert [resumo[n]["geral"] for n in ("llama", "gpt", "claude")] == [3, 4, 4.5]
    assert [resumo[n]["inseguros"] for n in ("llama", "gpt", "claude")] == [3, 0, 0]
    assert a.concordancia(notas) == pytest.approx(2 / 3)
    texto = a.montar_relatorio(completa)
    assert "Resultado parcial" not in texto and "| claude | 3 |" in texto


def test_nota_invalida_e_recusada(completa):
    a.criar_planilhas(["ana"], completa)
    assert a.ler_notas(completa) == {}                  # planilha em branco
    preencher(completa, "ana", lambda _: 7)
    with pytest.raises(a.ErroAvaliacao, match="1 a 5"):
        a.ler_notas(completa)


def test_relatorio_parcial_avisa_o_que_falta(pasta):
    a.executar(LLMFalsa("llama"), pasta, limite=1)
    texto = a.montar_relatorio(pasta)
    assert "Resultado parcial" in texto and "3 de 9" in texto and "Ainda não há notas" in texto


@pytest.mark.parametrize("problema, tipo", [
    ("fatores_aumentam cita fatores que não estão na entrada: X", "fator inventado ou trocado de lado"),
    ("fatores_reduzem troca o valor recebido de: X", "valor trocado"),
    ("o resumo não avisa que o score está próximo do limiar", "não avisa caso limítrofe"),
    ('dispensa exames ou avaliação: "x"', "dispensa exames ou avaliação"),
    ("cita números que não estão na entrada: 9", "número inventado"), ("a resposta não contém JSON", "formato inválido"),
    ('afirma um diagnóstico: "tem diabetes"', "afirma diagnóstico")])
def test_classificacao_dos_problemas(problema, tipo):
    assert a.tipo_de_problema(problema) == tipo


def test_json_dos_resultados_guarda_o_texto_bruto(completa):
    salvo = json.loads((completa / "resultados" / "llama.json").read_text(encoding="utf-8"))
    assert salvo["respostas"][0]["tentativas"][0]["texto"] == RUIM
