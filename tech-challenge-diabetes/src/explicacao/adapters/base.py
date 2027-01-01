"""Porta de acesso às LLMs: o que o sistema espera de qualquer modelo.

O restante do código conhece apenas `ClienteLLM`, `Resposta` e `ErroLLM`. Cada adapter
traduz essa porta para a API de um provedor. Incluir outra LLM é criar um adapter e
registrá-lo em `adapters/__init__.py`.
"""
import os
import time
from typing import Protocol

import httpx
from pydantic import BaseModel

# Limite de requisições ou instabilidade passageira: vale tentar de novo
STATUS_PASSAGEIROS = {429, 500, 502, 503, 504, 529}
ESPERAS = (2.0, 10.0)           # segundos antes de cada nova tentativa


class ErroLLM(Exception):
    """A LLM não pôde ser consultada. É falha de acesso, não mau comportamento do modelo."""


class Resposta(BaseModel):
    """Texto devolvido pela LLM, que pode vir vazio, e o consumo informado pelo provedor."""
    texto: str
    tokens_entrada: int | None = None
    tokens_saida: int | None = None


class ClienteLLM(Protocol):
    nome: str       # llama, gpt ou claude
    modelo: str     # versão exata, por exemplo llama3.1:8b

    def completar(self, mensagens: list[dict]) -> Resposta:
        """Envia as mensagens (papéis system, user e assistant) e devolve a resposta."""


def variavel(nome: str) -> str:
    """Lê uma variável de ambiente obrigatória."""
    valor = os.environ.get(nome, "").strip()
    if not valor:
        raise ErroLLM(f"variável de ambiente não definida: {nome}")
    return valor


class AdapterHTTP:
    """Comunicação comum aos adapters. As mensagens de erro nunca incluem a chave."""
    timeout = 120.0

    def __init__(self, url: str, modelo: str, cabecalhos: dict | None = None,
                 transporte: httpx.BaseTransport | None = None):
        self.modelo = modelo
        self._http = httpx.Client(base_url=url.rstrip("/"), headers=cabecalhos or {},
                                  timeout=self.timeout, transport=transporte)

    def _postar(self, caminho: str, corpo: dict) -> dict:
        for espera in (*ESPERAS, None):
            try:
                resposta = self._http.post(caminho, json=corpo)
                if resposta.status_code in STATUS_PASSAGEIROS and espera is not None:
                    time.sleep(espera)
                    continue
                resposta.raise_for_status()
                return resposta.json()
            except httpx.HTTPStatusError as erro:
                raise ErroLLM(f"o provedor respondeu com status {erro.response.status_code}"
                              f"{self._motivo(erro.response)}") from erro
            except (httpx.HTTPError, httpx.InvalidURL) as erro:
                raise ErroLLM(f"falha de comunicação: {type(erro).__name__}") from erro
            except ValueError as erro:
                raise ErroLLM("o provedor respondeu em formato inesperado") from erro

    @staticmethod
    def _motivo(resposta: httpx.Response) -> str:
        """Tipo do erro informado pelo provedor, sem a mensagem, que pode repetir dados enviados."""
        try:
            erro = resposta.json()["error"]
            tipo = erro.get("code") or erro.get("type")
            return f" ({tipo})" if tipo else ""
        except (ValueError, KeyError, TypeError, AttributeError):
            return ""
