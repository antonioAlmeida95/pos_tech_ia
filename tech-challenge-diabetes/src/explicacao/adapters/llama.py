"""Llama, executado no próprio computador pelo Ollama. Não exige chave.

Variáveis de ambiente, todas opcionais:
    LLAMA_MODELO   padrão: llama3.1:8b
    LLAMA_URL      padrão: http://localhost:11434/v1
"""
import os

from src.explicacao.adapters.chat_completions import AdapterChatCompletions


class AdapterLlama(AdapterChatCompletions):
    nome = "llama"
    timeout = 300.0             # sem placa de vídeo, uma resposta pode passar de um minuto
    parametros = {"temperature": 0, "seed": 42}     # reduz a variação entre execuções

    @classmethod
    def do_ambiente(cls, transporte=None) -> "AdapterLlama":
        return cls(os.environ.get("LLAMA_URL") or "http://localhost:11434/v1",
                   os.environ.get("LLAMA_MODELO") or "llama3.1:8b", transporte=transporte)
