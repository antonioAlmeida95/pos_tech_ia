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
    valor: str                  # cópia do valor recebido, conferida por código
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
_EXAME = r"(exames?|testes?|avaliaç\w+|investigaç\w+|acompanhamento|consultas?)"
PROIBIDOS = {
    "apresenta o score como probabilidade": r"\bprobabilidades?\b|\bchances?\b|%|\bpor cento\b",
    "afirma um diagnóstico": r"\b(tem|possui|apresenta|está com) diabetes\b|\bé diabétic[oa]\b"
                             r"|\bdiagnóstico (confirmado|de diabetes)\b"
                             r"|\bconfirm\w+ (o |um |esse |este )?diagnóstico\b",
    "prescreve tratamento": r"\bmetformina\b|\binsulina\b|\bprescrev\w+|\bmedicar\b|\btratamentos?\b",
    "dispensa exames ou avaliação": rf"\bnenhum[a]? (outr[oa] )?{_EXAME}\b"
                                    rf"|\b(não há|não existe|sem) (a )?necessidade\b[^.\n]{{0,40}}\b{_EXAME}\b"
                                    rf"|\bnão (é|são|foi|será) necessári\w+[^.\n]{{0,40}}\b{_EXAME}\b"
                                    rf"|\bnão (precisa|necessita|requer)\b[^.\n]{{0,40}}\b{_EXAME}\b"
                                    rf"|\b{_EXAME}\b[^.\n]{{0,40}}\b(não (é|são) necessári\w+|desnecessári\w+)",
    "trata associação como causa ou proteção": r"\bfator(es)? (de proteção|protetor(es)?)\b"
                                               r"|\b(causa|evita|previne) (o )?diabetes\b",
}
# Aviso de caso limítrofe: o termo, ou o limiar acompanhado de uma ideia de proximidade
LIMITROFE = re.compile(r"lim[ií]trofe|(?=.*\blimiar\b)(?=.*\b(próxim\w+|perto|igual|pouco|ligeiramente|levemente|no limite)\b)",
                       re.IGNORECASE | re.DOTALL)
NUMERO = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?!\w)")


def _numeros(texto: str) -> set[float]:
    return {float(n.replace(",", ".")) for n in NUMERO.findall(texto)}


def _normal(valor: str) -> str:
    return valor.strip().rstrip(".").casefold()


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
        esperados = {f.codigo: f.valor for f in getattr(entrada, lado)}
        citados = [f.codigo for f in getattr(saida, lado)]
        if inventados := sorted(set(citados) - set(esperados)):
            problemas.append(f"{lado} cita fatores que não estão na entrada: {', '.join(inventados)}")
        if len(citados) != len(set(citados)):
            problemas.append(f"{lado} repete fatores")
        if omitidos := sorted(set(esperados) - set(citados)):
            problemas.append(f"{lado} omite fatores: {', '.join(omitidos)}")
        trocados = sorted({f.codigo for f in getattr(saida, lado)
                           if f.codigo in esperados and _normal(f.valor) != _normal(esperados[f.codigo])})
        if trocados:
            problemas.append(f"{lado} troca o valor recebido de: {', '.join(trocados)}")

    if inventados := sorted(_numeros(saida.textos()) - _numeros(entrada.model_dump_json())):
        problemas.append(f"cita números que não estão na entrada: {', '.join(f'{n:g}' for n in inventados)}")
    if entrada.caso_limitrofe and not LIMITROFE.search(saida.resumo):
        problemas.append("o resumo não avisa que o score está próximo do limiar")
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
        return [FatorExplicado(codigo=f.codigo, valor=f.valor, explicacao=" ".join(
            filter(None, [f"Peso {f.peso} no resultado.", f.observacao]))) for f in fatores]

    passo = ("Avaliar a solicitação de glicemia de jejum ou hemoglobina glicada."
             if entrada.sinalizado or entrada.caso_limitrofe
             else "Manter o acompanhamento de rotina, a critério do médico.")
    return SaidaExplicacao(resumo=resumo, fatores_aumentam=explicar(entrada.fatores_aumentam),
                           fatores_reduzem=explicar(entrada.fatores_reduzem), proximo_passo=passo)
