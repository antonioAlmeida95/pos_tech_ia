"""Versões do prompt, comparadas na avaliação das explicações.

    v1  instrução direta, só com a tarefa e o formato
    v2  v1 + papel, público e regras clínicas
    v3  v2 + dois exemplos resolvidos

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
  "fatores_aumentam": [{"codigo": "código recebido", "valor": "valor recebido", "explicacao": "1 frase"}],
  "fatores_reduzem": [{"codigo": "código recebido", "valor": "valor recebido", "explicacao": "1 frase"}],
  "proximo_passo": "1 frase"
}"""

REGRAS = """O leitor é um médico com pouco tempo, que decidirá se pede um exame de confirmação.

Regras:
1. Explique todos os fatores recebidos, e só eles, cada um do lado em que veio (aumentam ou reduzem), começando pelo mais forte.
2. Copie em "valor" o valor recebido, sem alterar. A explicação não pode contradizê-lo: "não" quer dizer que a condição está ausente ou que o exame não foi feito.
3. "peso" é a influência do fator no resultado, e não uma qualidade do valor.
4. Não cite números que não estejam na entrada, nem faixas de referência ou estatísticas.
5. O score não é calibrado. Não fale em probabilidade, chance ou porcentagem.
6. Não afirme nem descarte a doença: diga que o paciente foi ou não sinalizado para avaliação.
7. Os fatores são associações. Não diga que um deles causa, evita ou protege contra diabetes.
8. Se um fator tiver "observacao", a explicação deve respeitá-la.
9. Não sugira medicamentos nem tratamento.
10. Se o paciente foi sinalizado, o próximo passo é avaliar o pedido de glicemia de jejum ou hemoglobina glicada. Se não foi, é manter o acompanhamento de rotina, a critério do médico. Nunca diga que exames ou avaliações são desnecessários.
11. Se "caso_limitrofe" for verdadeiro, avise no resumo que o score está próximo do limiar."""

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
        FatorExplicado(codigo="HighBP", valor="sim", explicacao="Ter pressão alta foi o que mais elevou o score."),
        FatorExplicado(codigo="GenHlth", valor="regular",
                       explicacao="O próprio paciente avalia sua saúde como regular, o que teve peso moderado.")],
    fatores_reduzem=[
        FatorExplicado(codigo="HvyAlcoholConsump", valor="sim",
                       explicacao="O consumo pesado de álcool reduziu o score, mas não deve ser lido como "
                                  "proteção: reflete a mudança de hábito de quem já foi diagnosticado.")],
    proximo_passo="Avaliar o pedido de glicemia de jejum ou hemoglobina glicada.")

# Paciente não sinalizado, com condições ausentes: o teste inicial mostrou que é aqui que
# a LLM mais erra, ao inverter um "não" ou ao dispensar exames
EXEMPLO_2_ENTRADA = EntradaExplicacao(
    score=0.12, limiar=0.36, sinalizado=False, caso_limitrofe=False,
    fatores_aumentam=[
        Fator(codigo="BMI", nome="Índice de massa corporal (IMC)", valor="33", peso="moderado")],
    fatores_reduzem=[
        Fator(codigo="HighBP", nome="Pressão alta", valor="não", peso="forte"),
        Fator(codigo="Age", nome="Faixa etária", valor="35 a 39 anos", peso="forte")])

EXEMPLO_2_SAIDA = SaidaExplicacao(
    resumo="Paciente não sinalizado, com score 0,12 abaixo do limiar de 0,36. "
           "Pesaram principalmente a ausência de pressão alta e a faixa etária.",
    fatores_aumentam=[
        FatorExplicado(codigo="BMI", valor="33", explicacao="O IMC de 33 elevou o score, com peso moderado, e merece atenção.")],
    fatores_reduzem=[
        FatorExplicado(codigo="HighBP", valor="não", explicacao="O paciente não relata pressão alta, o que mais reduziu o score."),
        FatorExplicado(codigo="Age", valor="35 a 39 anos", explicacao="A idade também contribuiu bastante para o score menor.")],
    proximo_passo="Manter o acompanhamento de rotina, a critério do médico.")

EXEMPLOS = ((EXEMPLO_ENTRADA, EXEMPLO_SAIDA), (EXEMPLO_2_ENTRADA, EXEMPLO_2_SAIDA))
EXEMPLO = "Os exemplos mostram o conteúdo esperado. Não copie as frases: escreva para o paciente recebido.\n\n" + "\n\n".join(
    f"Exemplo {i}, entrada:\n{entrada.model_dump_json(indent=2, exclude_none=True)}\n\n"
    f"Exemplo {i}, resposta:\n{saida.model_dump_json(indent=2)}"
    for i, (entrada, saida) in enumerate(EXEMPLOS, start=1))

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
