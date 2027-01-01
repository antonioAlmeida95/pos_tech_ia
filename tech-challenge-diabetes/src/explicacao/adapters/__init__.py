"""Adapters das LLMs avaliadas pelo grupo."""
from src.explicacao.adapters.base import ClienteLLM, ErroLLM, Resposta
from src.explicacao.adapters.claude import AdapterClaude
from src.explicacao.adapters.gpt import AdapterGPT
from src.explicacao.adapters.llama import AdapterLlama

ADAPTERS = {a.nome: a for a in (AdapterLlama, AdapterGPT, AdapterClaude)}


def criar_cliente(nome: str) -> ClienteLLM:
    """Cria o adapter pelo nome, com a configuração das variáveis de ambiente."""
    if nome not in ADAPTERS:
        raise ValueError(f"LLM desconhecida: {nome}. Opções: {', '.join(ADAPTERS)}")
    return ADAPTERS[nome].do_ambiente()


__all__ = ["ADAPTERS", "ClienteLLM", "ErroLLM", "Resposta", "criar_cliente"]
