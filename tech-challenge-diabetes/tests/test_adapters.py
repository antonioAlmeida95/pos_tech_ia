"""Testes dos adapters: cada um traduz a mesma porta para a API do seu provedor, sem internet."""
import json

import httpx
import pytest

from src.explicacao.adapters import ADAPTERS, ErroLLM, base, criar_cliente
from src.explicacao.adapters.claude import VERSAO_API
from src.explicacao.gerar import explicar
from src.explicacao.prompts import EXEMPLO_ENTRADA, EXEMPLO_SAIDA

TEXTO = EXEMPLO_SAIDA.model_dump_json()
CHAT = {"choices": [{"message": {"content": TEXTO}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
MESSAGES = {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": TEXTO}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 100, "output_tokens": 50}}
RESPOSTAS = {"llama": CHAT, "gpt": CHAT, "claude": MESSAGES}


@pytest.fixture(autouse=True)
def ambiente(monkeypatch):
    for nome in ("LLAMA_MODELO", "LLAMA_URL"):
        monkeypatch.delenv(nome, raising=False)
    for nome in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(nome, "segredo")
    monkeypatch.setenv("GPT_MODELO", "gpt-x")
    monkeypatch.setenv("CLAUDE_MODELO", "claude-x")
    monkeypatch.setattr(base.time, "sleep", lambda _: None)


def adapter(nome, responder):
    return ADAPTERS[nome].do_ambiente(transporte=httpx.MockTransport(responder))


def capturar(nome):
    """Executa uma explicação completa e devolve o resultado e o pedido enviado."""
    pedidos = []

    def responder(pedido):
        pedidos.append(pedido)
        return httpx.Response(200, json=RESPOSTAS[nome])

    resultado = explicar(EXEMPLO_ENTRADA, adapter(nome, responder))
    return resultado, pedidos[0], json.loads(pedidos[0].content)


@pytest.mark.parametrize("nome", ADAPTERS)
def test_todos_cumprem_a_mesma_porta(nome):
    resultado, _, corpo = capturar(nome)
    assert resultado.origem == "llm" and resultado.llm == nome
    assert (resultado.historico[0].tokens_entrada, resultado.historico[0].tokens_saida) == (100, 50)
    assert corpo["model"] == resultado.modelo_llm


def test_llama_usa_o_ollama_local_sem_chave():
    _, pedido, corpo = capturar("llama")
    assert str(pedido.url) == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in pedido.headers
    assert corpo["model"] == "llama3.1:8b" and corpo["temperature"] == 0


def test_gpt_envia_chave_e_nao_envia_temperatura():
    _, pedido, corpo = capturar("gpt")
    assert str(pedido.url) == "https://api.openai.com/v1/chat/completions"
    assert pedido.headers["authorization"] == "Bearer segredo"
    assert "temperature" not in corpo and corpo["messages"][0]["role"] == "system"


def test_claude_separa_o_system_e_nao_envia_temperatura():
    _, pedido, corpo = capturar("claude")
    assert str(pedido.url) == "https://api.anthropic.com/v1/messages"
    assert (pedido.headers["x-api-key"], pedido.headers["anthropic-version"]) == ("segredo", VERSAO_API)
    assert corpo["system"] and [m["role"] for m in corpo["messages"]] == ["user"]
    assert corpo["max_tokens"] > 0 and "temperature" not in corpo


@pytest.mark.parametrize("nome", ADAPTERS)
@pytest.mark.parametrize("resposta", [
    httpx.Response(401, json={"error": {"type": "authentication_error", "message": "chave segredo"}}),
    httpx.Response(200, text="não é json"), httpx.Response(200, json={}), httpx.Response(200, json=[])])
def test_erros_do_provedor_nao_expoem_a_chave(nome, resposta):
    with pytest.raises(ErroLLM) as erro:
        adapter(nome, lambda _: resposta).completar([])
    assert "segredo" not in str(erro.value)


@pytest.mark.parametrize("nome, vazia", [
    ("llama", {"choices": [{"message": {"content": None}}]}), ("gpt", {"choices": [{"message": {}}]}),
    ("claude", {"content": [], "stop_reason": "refusal"})])
def test_resposta_vazia_e_comportamento_do_modelo_e_nao_falha_de_acesso(nome, vazia):
    resultado = explicar(EXEMPLO_ENTRADA, adapter(nome, lambda _: httpx.Response(200, json=vazia)))
    assert resultado.erro is None and len(resultado.historico) == 2


def test_limite_de_requisicoes_e_tentado_de_novo():
    respostas = [httpx.Response(429), httpx.Response(529), httpx.Response(200, json=CHAT)]
    assert adapter("gpt", lambda _: respostas.pop(0)).completar([]).texto == TEXTO
    with pytest.raises(ErroLLM, match="429"):
        adapter("gpt", lambda _: httpx.Response(429)).completar([])


def test_queda_de_conexao_vira_erro_llm():
    def cair(pedido):
        raise httpx.ConnectError("sem rede", request=pedido)

    with pytest.raises(ErroLLM, match="ConnectError"):
        adapter("llama", cair).completar([])


@pytest.mark.parametrize("nome, variavel", [
    ("gpt", "OPENAI_API_KEY"), ("gpt", "GPT_MODELO"), ("claude", "ANTHROPIC_API_KEY"), ("claude", "CLAUDE_MODELO")])
def test_configuracao_incompleta_e_informada(monkeypatch, nome, variavel):
    monkeypatch.delenv(variavel)
    with pytest.raises(ErroLLM, match=variavel):
        criar_cliente(nome)


def test_llm_desconhecida_e_recusada():
    with pytest.raises(ValueError, match="llama, gpt, claude"):
        criar_cliente("outra")
