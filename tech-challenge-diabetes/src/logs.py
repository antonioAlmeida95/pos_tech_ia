"""Logging do projeto: mensagens legíveis no terminal e registros JSON em arquivo.

O arquivo tem um objeto JSON por linha, para acompanhar a evolução de cada execução
e gerar gráficos depois. Campos extras vão em `extra={"dados": {...}}`.
"""
import json
import logging
from datetime import datetime, timezone
from pathlib import Path


class FormatoJson(logging.Formatter):
    def format(self, registro: logging.LogRecord) -> str:
        linha = {
            "momento": datetime.fromtimestamp(registro.created, timezone.utc).isoformat(),
            "nivel": registro.levelname,
            "origem": registro.name,
            "mensagem": registro.getMessage(),
            **getattr(registro, "dados", {}),
        }
        if registro.exc_info:
            linha["erro"] = self.formatException(registro.exc_info)
        return json.dumps(linha, ensure_ascii=False, default=str)


class FormatoTerminal(logging.Formatter):
    def format(self, registro: logging.LogRecord) -> str:
        texto = super().format(registro)
        dados = getattr(registro, "dados", {})
        campos = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                          for k, v in dados.items())
        return f"{texto} | {campos}" if campos else texto


def configurar_logs(arquivo: Path | None = None, nivel: int = logging.INFO) -> None:
    """Configura o logger `src`; chamar de novo substitui a configuração anterior."""
    raiz = logging.getLogger("src")
    for handler in raiz.handlers[:]:
        raiz.removeHandler(handler)
        handler.close()
    raiz.setLevel(nivel)
    raiz.propagate = False

    terminal = logging.StreamHandler()
    terminal.setFormatter(FormatoTerminal("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    raiz.addHandler(terminal)

    if arquivo is not None:
        arquivo.parent.mkdir(parents=True, exist_ok=True)
        em_arquivo = logging.FileHandler(arquivo, encoding="utf-8")
        em_arquivo.setFormatter(FormatoJson())
        raiz.addHandler(em_arquivo)
