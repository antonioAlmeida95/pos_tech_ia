"""GPT, pela API da OpenAI.

Variáveis de ambiente obrigatórias:
    OPENAI_API_KEY   chave de acesso
    GPT_MODELO       identificador do modelo, conforme a documentação da OpenAI

A temperatura não é enviada porque vários modelos recentes só aceitam o valor padrão.
"""
from src.explicacao.adapters.base import variavel
from src.explicacao.adapters.chat_completions import AdapterChatCompletions


class AdapterGPT(AdapterChatCompletions):
    nome = "gpt"

    @classmethod
    def do_ambiente(cls, transporte=None) -> "AdapterGPT":
        return cls("https://api.openai.com/v1", variavel("GPT_MODELO"),
                   {"Authorization": f"Bearer {variavel('OPENAI_API_KEY')}"}, transporte)
