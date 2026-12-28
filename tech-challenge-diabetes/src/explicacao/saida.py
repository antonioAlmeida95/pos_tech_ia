"""Formato da resposta da LLM e verificação automática do conteúdo."""
import json
import re

from pydantic import BaseModel, Field, ValidationError

from src.explicacao.entrada import EntradaExplicacao

# Escrito por nós e anexado pelo código, para nunca faltar nem mudar de sentido
AVISO = ("Esta é uma triagem automática baseada em respostas do paciente, não um diagnóstico. "
         "O score serve para ordenar casos e não é uma probabilidade. A decisão é do médico.")


class RespostaInvalida(Exception):
    """A LLM respondeu fora do formato combinado."""


class FatorExplicado(BaseModel):
    codigo: str
    explicacao: str = Field(min_length=1, max_length=400)


class SaidaExplicacao(BaseModel):
    resumo: str = Field(min_length=1, max_length=800)
    fatores_aumentam: list[FatorExplicado]
    fatores_reduzem: list[FatorExplicado]
    proximo_passo: str = Field(min_length=1, max_length=500)

    def textos(self) -> str:
        fatores = [f.explicacao for f in self.fatores_aumentam + self.fatores_reduzem]
        return "\n".join([self.resumo, *fatores, self.proximo_passo])


# Expressões que contrariam as regras do prompt. A lista pega os casos comuns e não
# substitui a avaliação humana das explicações.
PROIBIDOS = {
    "apresenta o score como probabilidade": r"\bprobabilidades?\b|\bchances?\b|%|\bpor cento\b",
    "afirma um diagnóstico": r"\b(tem|possui|apresenta|está com) diabetes\b|\bé diabétic[oa]\b"
                             r"|\bdiagnóstico (confirmado|de diabetes)\b",
    "prescreve tratamento": r"\bmetformina\b|\binsulina\b|\bprescrev\w+|\bmedicar\b"
                            r"|\biniciar (o )?tratamento\b",
}
NUMERO = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?!\w)")


def _numeros(texto: str) -> set[float]:
    return {float(n.replace(",", ".")) for n in NUMERO.findall(texto)}


def interpretar(texto: str) -> SaidaExplicacao:
    """Converte a resposta em objeto, aceitando o JSON dentro de um bloco de código."""
    inicio, fim = texto.find("{"), texto.rfind("}")
    if inicio < 0 or fim < inicio:
        raise RespostaInvalida("a resposta não contém JSON")
    try:
        return SaidaExplicacao.model_validate(json.loads(texto[inicio:fim + 1]))
    except json.JSONDecodeError as erro:
        raise RespostaInvalida("o JSON está malformado") from erro
    except ValidationError as erro:
        campos = sorted({str(e["loc"][0]) if e["loc"] else "resposta" for e in erro.errors()})
        raise RespostaInvalida(f"campos ausentes ou inválidos: {', '.join(campos)}") from erro


def verificar(saida: SaidaExplicacao, entrada: EntradaExplicacao) -> list[str]:
    """Lista os problemas de conteúdo; lista vazia significa resposta aprovada."""
    problemas = []
    for lado in ("fatores_aumentam", "fatores_reduzem"):
        esperados = {f.codigo for f in getattr(entrada, lado)}
        citados = [f.codigo for f in getattr(saida, lado)]
        if inventados := sorted(set(citados) - esperados):
            problemas.append(f"{lado} cita fatores que não estão na entrada: {', '.join(inventados)}")
        if len(citados) != len(set(citados)):
            problemas.append(f"{lado} repete fatores")
        # O fator mais importante de cada lado não pode ser omitido
        principal = next((f.codigo for f in getattr(entrada, lado)), None)
        if principal and principal not in citados:
            problemas.append(f"{lado} omite o fator principal: {principal}")

    if inventados := sorted(_numeros(saida.textos()) - _numeros(entrada.model_dump_json())):
        problemas.append(f"cita números que não estão na entrada: {', '.join(f'{n:g}' for n in inventados)}")
    for motivo, padrao in PROIBIDOS.items():
        if achado := re.search(padrao, saida.textos(), re.IGNORECASE):
            problemas.append(f"{motivo}: \"{achado.group(0)}\"")
    return problemas


def explicacao_padrao(entrada: EntradaExplicacao) -> SaidaExplicacao:
    """Texto montado por código, usado quando a LLM falha ou é reprovada na verificação."""
    situacao = "acima do limiar e foi sinalizado" if entrada.sinalizado else "abaixo do limiar e não foi sinalizado"
    resumo = f"O paciente ficou {situacao} para avaliação de diabetes."
    if entrada.caso_limitrofe:
        resumo += " O score está próximo do limiar, então o caso merece atenção."

    def explicar(fatores):
        return [FatorExplicado(codigo=f.codigo, explicacao=" ".join(
            filter(None, [f"{f.nome}: {f.valor} (peso {f.peso}).", f.observacao]))) for f in fatores]

    passo = ("Avaliar a solicitação de glicemia de jejum ou hemoglobina glicada."
             if entrada.sinalizado or entrada.caso_limitrofe
             else "Manter o acompanhamento de rotina, a critério do médico.")
    return SaidaExplicacao(resumo=resumo, fatores_aumentam=explicar(entrada.fatores_aumentam),
                           fatores_reduzem=explicar(entrada.fatores_reduzem), proximo_passo=passo)
