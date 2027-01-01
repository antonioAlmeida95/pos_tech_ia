"""Claude, pela Messages API da Anthropic.

Variáveis de ambiente obrigatórias:
    ANTHROPIC_API_KEY   chave de acesso
    CLAUDE_MODELO       identificador do modelo, conforme a documentação da Anthropic

Duas diferenças em relação ao formato da OpenAI: as instruções vão no campo `system`, e a
resposta vem em blocos. A temperatura não é enviada porque os modelos recentes a recusam.
"""
from src.explicacao.adapters.base import AdapterHTTP, ErroLLM, Resposta, variavel

VERSAO_API = "2026-10-21"
MAX_TOKENS = 8000               # obrigatório na API; inclui o raciocínio, quando houver


class AdapterClaude(AdapterHTTP):
    nome = "claude"

    @classmethod
    def do_ambiente(cls, transporte=None) -> "AdapterClaude":
        return cls("https://api.anthropic.com/v1", variavel("CLAUDE_MODELO"),
                   {"x-api-key": variavel("ANTHROPIC_API_KEY"), "anthropic-version": VERSAO_API}, transporte)

    def completar(self, mensagens: list[dict]) -> Resposta:
        sistema = "\n\n".join(m["content"] for m in mensagens if m["role"] == "system")
        dados = self._postar("/messages", {
            "model": self.modelo, "max_tokens": MAX_TOKENS, "system": sistema,
            "messages": [m for m in mensagens if m["role"] != "system"]})
        try:
            texto = "".join(b["text"] for b in dados["content"] if b["type"] == "text")
            uso = dados.get("usage") or {}
            return Resposta(texto=texto, tokens_entrada=uso.get("input_tokens"),
                            tokens_saida=uso.get("output_tokens"))
        except (KeyError, TypeError, AttributeError) as erro:
            raise ErroLLM("o provedor respondeu em formato inesperado") from erro
