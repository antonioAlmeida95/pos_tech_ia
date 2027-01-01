"""Testes das explicações, sem internet nem chave de acesso."""
import json

import numpy as np
import pandas as pd
import pytest
import shap
from xgboost import XGBClassifier

from src.config import FEATURES
from src.explicacao import gerar
from src.explicacao.adapters import ErroLLM, Resposta
from src.explicacao.entrada import Triagem
from src.explicacao.prompts import EXEMPLO_ENTRADA, EXEMPLO_SAIDA, EXEMPLOS, PROMPTS, montar_mensagens
from src.explicacao.rotulos import CATEGORIAS, NOMES, descrever, observar
from src.explicacao.saida import AVISO, RespostaInvalida, explicacao_padrao, interpretar, verificar

RESPOSTA_BOA = EXEMPLO_SAIDA.model_dump_json()


class ClienteFalso:
    """Devolve as respostas combinadas, na ordem, e guarda o que recebeu."""
    nome, modelo = "llama", "falso"

    def __init__(self, *respostas):
        self.respostas, self.recebidas = list(respostas), []

    def completar(self, mensagens):
        self.recebidas.append(mensagens)
        resposta = self.respostas.pop(0)
        if isinstance(resposta, Exception):
            raise resposta
        return Resposta(texto=resposta, tokens_saida=10)


def com(**mudancas) -> str:
    return EXEMPLO_SAIDA.model_copy(update=mudancas).model_dump_json()


@pytest.fixture(scope="module")
def triagem():
    rng = np.random.default_rng(0)
    features = ["HighBP", "BMI", "GenHlth", "CholCheck"]
    X = pd.DataFrame({"HighBP": rng.integers(0, 2, 800), "BMI": rng.integers(18, 50, 800),
                      "GenHlth": rng.integers(1, 6, 800), "CholCheck": rng.integers(0, 2, 800)})
    y = (X["HighBP"] + X["BMI"] / 50 + X["GenHlth"] / 5 + rng.normal(0, 0.2, 800) > 1.9).astype(int)
    modelo = XGBClassifier(n_estimators=40, max_depth=3, random_state=0).fit(X, y)
    return Triagem(modelo, 0.4, features), X


# --- rótulos e entrada ---

def test_todas_as_perguntas_tem_nome():
    assert set(NOMES) == set(FEATURES)


@pytest.mark.parametrize("codigo, valor, texto", [
    ("Age", 9, "60 a 64 anos"), ("GenHlth", 5, "ruim"), ("BMI", 31.0, "31"),
    ("PhysHlth", 5, "5 de 30 dias"), ("HighBP", 1, "sim"), ("Sex", 0, "feminino")])
def test_descricao_dos_valores(codigo, valor, texto):
    assert descrever(codigo, valor) == texto


def test_categorias_cobrem_todos_os_codigos():
    assert {c: len(v) for c, v in CATEGORIAS.items()} == {"Sex": 2, "GenHlth": 5, "Age": 13, "Education": 6, "Income": 8}


def test_contribuicoes_iguais_as_do_shap(triagem):
    t, X = triagem
    assert np.allclose(t.contribuicoes(X.head(50)), shap.TreeExplainer(t.modelo)(X.head(50)).values, atol=1e-4)


def test_entrada_reflete_o_modelo(triagem):
    t, _ = triagem
    alto = t.avaliar({"HighBP": 1, "BMI": 45, "GenHlth": 5, "CholCheck": 1})
    baixo = t.avaliar({"HighBP": 0, "BMI": 20, "GenHlth": 1, "CholCheck": 1})
    assert alto.sinalizado and not baixo.sinalizado
    assert "HighBP" in [f.codigo for f in alto.fatores_aumentam]
    assert "HighBP" in [f.codigo for f in baixo.fatores_reduzem]


def test_resposta_faltando_e_recusada(triagem):
    with pytest.raises(ValueError, match="GenHlth"):
        triagem[0].avaliar({"HighBP": 1, "BMI": 45, "CholCheck": 1})


# --- verificação da resposta ---

@pytest.mark.parametrize("entrada, saida", EXEMPLOS)
def test_exemplos_do_prompt_e_texto_padrao_passam_na_verificacao(entrada, saida):
    assert verificar(saida, entrada) == []
    for limitrofe in (True, False):
        caso = entrada.model_copy(update={"caso_limitrofe": limitrofe})
        assert verificar(explicacao_padrao(caso), caso) == []


def test_saude_boa_vem_com_a_escala():
    assert "escala" in observar("GenHlth", 3) and observar("GenHlth", 5) is None


@pytest.mark.parametrize("mudanca, trecho", [
    ({"resumo": "O paciente tem diabetes."}, "diagnóstico"),
    ({"resumo": "Há alta probabilidade de doença."}, "probabilidade"),
    ({"resumo": "O risco é de 58%."}, "probabilidade"),
    ({"resumo": "O IMC de 34 pesou no resultado."}, "números"),
    ({"proximo_passo": "Iniciar metformina."}, "prescreve"),
    ({"fatores_aumentam": []}, "omite fatores"),
    ({"fatores_aumentam": EXEMPLO_SAIDA.fatores_aumentam[:1]}, "omite fatores: GenHlth"),
    ({"proximo_passo": "Realizar exames para confirmar o diagnóstico."}, "diagnóstico"),
    ({"proximo_passo": "Discutir medidas de tratamento."}, "prescreve"),
    ({"resumo": "O sexo feminino é um fator de proteção."}, "causa ou proteção"),
    # Frases reais do Llama no teste inicial
    ({"proximo_passo": "Nenhum exame adicional é necessário, mas é importante manter a saúde."}, "dispensa"),
    ({"proximo_passo": "Não há necessidade de avaliação adicional."}, "dispensa"),
    ({"fatores_aumentam": EXEMPLO_SAIDA.fatores_aumentam + EXEMPLO_SAIDA.fatores_reduzem}, "não estão na entrada"),
])
def test_violacoes_sao_detectadas(mudanca, trecho):
    problemas = verificar(EXEMPLO_SAIDA.model_copy(update=mudanca), EXEMPLO_ENTRADA)
    assert any(trecho in p for p in problemas), problemas


def test_valor_trocado_e_detectado():
    trocado = EXEMPLO_SAIDA.fatores_aumentam[0].model_copy(update={"valor": "não"})
    saida = EXEMPLO_SAIDA.model_copy(update={"fatores_aumentam": [trocado, EXEMPLO_SAIDA.fatores_aumentam[1]]})
    assert verificar(saida, EXEMPLO_ENTRADA) == ["fatores_aumentam troca o valor recebido de: HighBP"]


@pytest.mark.parametrize("resumo, aprovado", [
    ("Sinalizado, com score próximo do limiar.", True), ("Trata-se de um caso limítrofe.", True),
    ("Score 0,58, igual ao limiar.", True), ("Paciente sinalizado para avaliação.", False),
    ("Score acima do limiar.", False)])
def test_caso_limitrofe_exige_aviso(resumo, aprovado):
    entrada = EXEMPLO_ENTRADA.model_copy(update={"caso_limitrofe": True})
    assert (verificar(EXEMPLO_SAIDA.model_copy(update={"resumo": resumo}), entrada) == []) is aprovado


@pytest.mark.parametrize("texto", [
    "Manter o acompanhamento de rotina, a critério do médico.",
    "O paciente não foi sinalizado para avaliação.", "Não ter feito o exame de colesterol reduziu o score."])
def test_textos_corretos_nao_sao_reprovados(texto):
    assert verificar(EXEMPLO_SAIDA.model_copy(update={"resumo": texto}), EXEMPLO_ENTRADA) == []


def test_texto_mostra_o_valor_recebido_e_nao_o_da_llm():
    invertido = EXEMPLO_SAIDA.fatores_aumentam[0].model_copy(update={"valor": "não"})
    texto = gerar.corpo_em_texto(EXEMPLO_ENTRADA, EXEMPLO_SAIDA.model_copy(update={"fatores_aumentam": [invertido]}))
    assert "- Pressão alta (sim): " in texto


def test_numeros_da_entrada_e_siglas_sao_aceitos():
    saida = EXEMPLO_SAIDA.model_copy(update={
        "resumo": "Score 0,58, acima de 0.36.", "proximo_passo": "Avaliar HbA1c."})
    assert verificar(saida, EXEMPLO_ENTRADA) == []


def test_interpretar_aceita_bloco_de_codigo_e_recusa_lixo():
    assert interpretar(f"```json\n{RESPOSTA_BOA}\n```") == EXEMPLO_SAIDA
    for ruim in ("sem json", "{quebrado}", '{"resumo": "só isto"}'):
        with pytest.raises(RespostaInvalida):
            interpretar(ruim)


# --- prompts ---

@pytest.mark.parametrize("versao", PROMPTS)
def test_dados_do_paciente_ficam_fora_das_instrucoes(versao):
    sistema, usuario = montar_mensagens(EXEMPLO_ENTRADA, versao)
    assert sistema["content"] == PROMPTS[versao]
    assert json.loads(usuario["content"])["score"] == EXEMPLO_ENTRADA.score


# --- fluxo completo ---

def test_resposta_boa_e_usada():
    r = gerar.explicar(EXEMPLO_ENTRADA, ClienteFalso(RESPOSTA_BOA))
    assert (r.origem, len(r.historico), r.erro, r.aviso) == ("llm", 1, None, AVISO)


def test_resposta_ruim_e_corrigida_na_segunda_tentativa():
    cliente = ClienteFalso(com(resumo="O paciente é diabético."), RESPOSTA_BOA)
    r = gerar.explicar(EXEMPLO_ENTRADA, cliente)
    assert (r.origem, len(r.historico)) == ("llm", 2)
    assert r.historico[0].problemas and not r.historico[1].problemas
    assert "diagnóstico" in cliente.recebidas[1][-1]["content"]


@pytest.mark.parametrize("cliente, tentativas", [
    (None, 0), (ClienteFalso(ErroLLM("fora do ar")), 0), (ClienteFalso("lixo", ""), 2)])
def test_falhas_levam_ao_texto_padrao(cliente, tentativas):
    r = gerar.explicar(EXEMPLO_ENTRADA, cliente)
    assert (r.origem, len(r.historico)) == ("padrao", tentativas)
    assert r.conteudo == explicacao_padrao(EXEMPLO_ENTRADA)


def test_falha_de_acesso_e_separada_de_resposta_ruim():
    assert gerar.explicar(EXEMPLO_ENTRADA, ClienteFalso(ErroLLM("fora do ar"))).erro == "fora do ar"
    assert gerar.explicar(EXEMPLO_ENTRADA, ClienteFalso("lixo", "lixo")).erro is None


def test_texto_do_terminal_mostra_a_origem():
    texto = gerar.em_texto(gerar.explicar(EXEMPLO_ENTRADA, ClienteFalso(RESPOSTA_BOA)))
    assert "[origem: llm (falso), prompt: v2]" in texto and AVISO in texto
