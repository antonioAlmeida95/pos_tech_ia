"""Acesso à LLM por uma interface única.

O cliente usa o formato de API da OpenAI (/chat/completions), aceito por vários provedores
pagos e por servidores locais como o Ollama. Trocar de LLM é mudar variáveis de ambiente:

    LLM_URL      endereço base, por exemplo http://localhost:11434/v1 (Ollama)
    LLM_MODELO   nome do modelo no provedor
    LLM_CHAVE    chave de acesso; dispensável em servidores locais
"""
import os
from typing import Protocol

import httpx


class ErroLLM(Exception):
    """A LLM não pôde ser consultada."""


class ClienteLLM(Protocol):
    modelo: str

    def completar(self, mensagens: list[dict]) -> str:
        """Envia as mensagens e devolve o texto da resposta."""


class ClienteHTTP:
    def __init__(self, url: str, modelo: str, chave: str | None = None, timeout: float = 60.0,
                 transporte: httpx.BaseTransport | None = None):
        self.modelo = modelo
        cabecalhos = {"Authorization": f"Bearer {chave}"} if chave else {}
        self._http = httpx.Client(base_url=url.rstrip("/"), headers=cabecalhos,
                                  timeout=timeout, transport=transporte)

    @classmethod
    def do_ambiente(cls) -> "ClienteHTTP":
        faltam = [v for v in ("LLM_URL", "LLM_MODELO") if not os.environ.get(v)]
        if faltam:
            raise ErroLLM(f"variáveis de ambiente não definidas: {', '.join(faltam)}")
        return cls(os.environ["LLM_URL"], os.environ["LLM_MODELO"], os.environ.get("LLM_CHAVE"))

    def completar(self, mensagens: list[dict]) -> str:
        corpo = {"model": self.modelo, "messages": mensagens, "response_format": {"type": "json_object"}}
        try:
            resposta = self._http.post("/chat/completions", json=corpo)
            resposta.raise_for_status()
            texto = resposta.json()["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as erro:
            raise ErroLLM(f"o provedor respondeu com status {erro.response.status_code}") from erro
        except (httpx.HTTPError, httpx.InvalidURL) as erro:
            raise ErroLLM(f"falha de comunicação: {type(erro).__name__}") from erro
        except (ValueError, KeyError, IndexError, TypeError) as erro:
            raise ErroLLM("o provedor respondeu em formato inesperado") from erro
        if not isinstance(texto, str) or not texto.strip():
            raise ErroLLM("o provedor devolveu uma resposta vazia")
        return texto
