"""Testes das explicações, sem internet nem chave de acesso."""
import json

import httpx
import numpy as np
import pandas as pd
import pytest
import shap
from xgboost import XGBClassifier

from src.config import FEATURES
from src.explicacao import gerar
from src.explicacao.cliente import ClienteHTTP, ErroLLM
from src.explicacao.entrada import Triagem
from src.explicacao.prompts import EXEMPLO_ENTRADA, EXEMPLO_SAIDA, PROMPTS, montar_mensagens
from src.explicacao.rotulos import CATEGORIAS, NOMES, descrever
from src.explicacao.saida import AVISO, RespostaInvalida, explicacao_padrao, interpretar, verificar

RESPOSTA_BOA = EXEMPLO_SAIDA.model_dump_json()


class ClienteFalso:
    """Devolve as respostas combinadas, na ordem, e guarda o que recebeu."""
    modelo = "falso"

    def __init__(self, *respostas):
        self.respostas, self.recebidas = list(respostas), []

    def completar(self, mensagens):
        self.recebidas.append(mensagens)
        resposta = self.respostas.pop(0)
        if isinstance(resposta, Exception):
            raise resposta
        return resposta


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

def test_exemplo_do_prompt_e_texto_padrao_passam_na_verificacao():
    assert verificar(EXEMPLO_SAIDA, EXEMPLO_ENTRADA) == []
    assert verificar(explicacao_padrao(EXEMPLO_ENTRADA), EXEMPLO_ENTRADA) == []


@pytest.mark.parametrize("mudanca, trecho", [
    ({"resumo": "O paciente tem diabetes."}, "diagnóstico"),
    ({"resumo": "Há alta probabilidade de doença."}, "probabilidade"),
    ({"resumo": "O risco é de 58%."}, "probabilidade"),
    ({"resumo": "O IMC de 34 pesou no resultado."}, "números"),
    ({"proximo_passo": "Iniciar metformina."}, "prescreve"),
    ({"fatores_aumentam": []}, "omite o fator principal"),
    ({"fatores_aumentam": EXEMPLO_SAIDA.fatores_aumentam + EXEMPLO_SAIDA.fatores_reduzem}, "não estão na entrada"),
])
def test_violacoes_sao_detectadas(mudanca, trecho):
    problemas = verificar(EXEMPLO_SAIDA.model_copy(update=mudanca), EXEMPLO_ENTRADA)
    assert any(trecho in p for p in problemas), problemas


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
    assert (r.origem, r.tentativas, r.problemas, r.aviso) == ("llm", 1, [], AVISO)


def test_resposta_ruim_e_corrigida_na_segunda_tentativa():
    cliente = ClienteFalso(com(resumo="O paciente é diabético."), RESPOSTA_BOA)
    r = gerar.explicar(EXEMPLO_ENTRADA, cliente)
    assert (r.origem, r.tentativas) == ("llm", 2)
    assert "diagnóstico" in cliente.recebidas[1][-1]["content"]


@pytest.mark.parametrize("cliente, tentativas", [
    (None, 0), (ClienteFalso(ErroLLM("fora do ar")), 1), (ClienteFalso("lixo", "lixo"), 2)])
def test_falhas_levam_ao_texto_padrao(cliente, tentativas):
    r = gerar.explicar(EXEMPLO_ENTRADA, cliente)
    assert (r.origem, r.tentativas) == ("padrao", tentativas)
    assert r.conteudo == explicacao_padrao(EXEMPLO_ENTRADA)


# --- cliente HTTP ---

def cliente_http(responder, chave="segredo"):
    return ClienteHTTP("http://llm.test/v1/", "modelo-x", chave, transporte=httpx.MockTransport(responder))


def test_cliente_envia_o_formato_esperado():
    def responder(pedido):
        corpo = json.loads(pedido.content)
        assert str(pedido.url) == "http://llm.test/v1/chat/completions"
        assert pedido.headers["Authorization"] == "Bearer segredo"
        assert corpo["model"] == "modelo-x" and corpo["messages"][0]["role"] == "system"
        return httpx.Response(200, json={"choices": [{"message": {"content": RESPOSTA_BOA}}]})

    assert gerar.explicar(EXEMPLO_ENTRADA, cliente_http(responder)).origem == "llm"


@pytest.mark.parametrize("resposta", [
    httpx.Response(401), httpx.Response(200, text="não é json"), httpx.Response(200, json={"choices": []}),
    httpx.Response(200, json={"choices": [{"message": {"content": None}}]})])
def test_erros_do_provedor_viram_erro_llm_sem_expor_a_chave(resposta):
    with pytest.raises(ErroLLM) as erro:
        cliente_http(lambda _: resposta).completar([])
    assert "segredo" not in str(erro.value)


def test_queda_de_conexao_vira_erro_llm():
    def cair(pedido):
        raise httpx.ConnectError("sem rede", request=pedido)

    with pytest.raises(ErroLLM):
        cliente_http(cair).completar([])


def test_ambiente_incompleto_e_informado(monkeypatch):
    monkeypatch.setenv("LLM_URL", "http://llm.test/v1")
    monkeypatch.delenv("LLM_MODELO", raising=False)
    with pytest.raises(ErroLLM, match="LLM_MODELO"):
        ClienteHTTP.do_ambiente()
