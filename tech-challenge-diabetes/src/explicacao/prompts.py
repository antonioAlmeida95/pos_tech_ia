"""Versões do prompt, comparadas na avaliação das explicações.

    v1  instrução direta, só com a tarefa e o formato
    v2  v1 + papel, público e regras clínicas
    v3  v2 + um exemplo resolvido

As três passam pela mesma verificação automática. A diferença entre elas mostra o
efeito de cada técnica de prompt.
"""
import json

from src.explicacao.entrada import EntradaExplicacao, Fator
from src.explicacao.saida import FatorExplicado, SaidaExplicacao

TAREFA = """Explique em português o resultado de um modelo de triagem de diabetes para um médico.
Você receberá um JSON com o score, o limiar, a decisão e os fatores que mais pesaram."""

FORMATO = """Responda somente com um JSON neste formato, sem texto fora dele:
{
  "resumo": "2 a 3 frases com a decisão e o que mais pesou",
  "fatores_aumentam": [{"codigo": "código recebido", "explicacao": "1 frase"}],
  "fatores_reduzem": [{"codigo": "código recebido", "explicacao": "1 frase"}],
  "proximo_passo": "1 frase"
}"""

REGRAS = """O leitor é um médico com pouco tempo, que decidirá se pede um exame de confirmação.

Regras:
1. Use apenas os fatores recebidos, cada um do lado em que veio (aumentam ou reduzem), e comece pelo mais forte.
2. Não cite números que não estejam na entrada, nem faixas de referência ou estatísticas.
3. O score não é calibrado. Não fale em probabilidade, chance ou porcentagem.
4. Não afirme nem descarte a doença: diga que o paciente foi ou não sinalizado para avaliação.
5. Os fatores são associações. Não diga que um deles causa ou evita diabetes.
6. Se um fator tiver "observacao", a explicação deve respeitá-la.
7. Não sugira medicamentos nem tratamento. Se o paciente foi sinalizado, o próximo passo é avaliar o pedido de glicemia de jejum ou hemoglobina glicada.
8. Se "caso_limitrofe" for verdadeiro, avise que o score está próximo do limiar."""

EXEMPLO_ENTRADA = EntradaExplicacao(
    score=0.58, limiar=0.36, sinalizado=True, caso_limitrofe=False,
    fatores_aumentam=[
        Fator(codigo="HighBP", nome="Pressão alta", valor="sim", peso="forte"),
        Fator(codigo="GenHlth", nome="Saúde geral autoavaliada", valor="regular", peso="moderado")],
    fatores_reduzem=[
        Fator(codigo="HvyAlcoholConsump", nome="Consumo pesado de álcool", valor="sim", peso="moderado",
              observacao="Não é proteção: quem já tem o diagnóstico tende a reduzir o álcool.")])

EXEMPLO_SAIDA = SaidaExplicacao(
    resumo="Paciente sinalizado para avaliação, com score 0,58 acima do limiar de 0,36. "
           "O que mais pesou foi a pressão alta, seguida da percepção de saúde regular.",
    fatores_aumentam=[
        FatorExplicado(codigo="HighBP", explicacao="A pressão alta foi o fator de maior peso e costuma "
                                                   "aparecer associada a alterações metabólicas."),
        FatorExplicado(codigo="GenHlth", explicacao="O próprio paciente avalia sua saúde como regular, "
                                                    "o que teve peso moderado.")],
    fatores_reduzem=[
        FatorExplicado(codigo="HvyAlcoholConsump",
                       explicacao="O consumo pesado de álcool reduziu o score, mas não deve ser lido como "
                                  "proteção: reflete a mudança de hábito de quem já foi diagnosticado.")],
    proximo_passo="Avaliar o pedido de glicemia de jejum ou hemoglobina glicada.")

EXEMPLO = (f"Exemplo de entrada:\n{EXEMPLO_ENTRADA.model_dump_json(indent=2, exclude_none=True)}\n\n"
           f"Exemplo de resposta:\n{EXEMPLO_SAIDA.model_dump_json(indent=2)}")

PROMPTS = {
    "v1": "\n\n".join([TAREFA, FORMATO]),
    "v2": "\n\n".join([TAREFA, REGRAS, FORMATO]),
    "v3": "\n\n".join([TAREFA, REGRAS, FORMATO, EXEMPLO]),
}


def montar_mensagens(entrada: EntradaExplicacao, versao: str) -> list[dict]:
    """Mensagens enviadas à LLM: instruções fixas e, separados delas, os dados do paciente."""
    if versao not in PROMPTS:
        raise ValueError(f"Prompt desconhecido: {versao}. Opções: {', '.join(PROMPTS)}")
    dados = json.dumps(entrada.model_dump(exclude_none=True), ensure_ascii=False, indent=2)
    return [{"role": "system", "content": PROMPTS[versao]}, {"role": "user", "content": dados}]


def pedir_correcao(mensagens: list[dict], resposta: str, problemas: list[str]) -> list[dict]:
    """Acrescenta a resposta reprovada e os motivos, para uma nova tentativa."""
    lista = "\n".join(f"- {p}" for p in problemas)
    return [*mensagens, {"role": "assistant", "content": resposta},
            {"role": "user", "content": f"A resposta tem problemas:\n{lista}\n\nCorrija e envie o JSON completo."}]
