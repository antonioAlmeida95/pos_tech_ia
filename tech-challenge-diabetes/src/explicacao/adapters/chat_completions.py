"""Formato /chat/completions da OpenAI, usado pelo GPT e também pelo Ollama."""
from src.explicacao.adapters.base import AdapterHTTP, ErroLLM, Resposta


class AdapterChatCompletions(AdapterHTTP):
    parametros: dict = {}       # o que cada modelo acrescenta ao pedido

    def completar(self, mensagens: list[dict]) -> Resposta:
        dados = self._postar("/chat/completions", {
            "model": self.modelo, "messages": mensagens,
            "response_format": {"type": "json_object"}, **self.parametros})
        try:
            texto = dados["choices"][0]["message"].get("content") or ""
            uso = dados.get("usage") or {}
            return Resposta(texto=texto, tokens_entrada=uso.get("prompt_tokens"),
                            tokens_saida=uso.get("completion_tokens"))
        except (KeyError, IndexError, TypeError, AttributeError) as erro:
            raise ErroLLM("o provedor respondeu em formato inesperado") from erro
