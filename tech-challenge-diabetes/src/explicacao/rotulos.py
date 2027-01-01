"""Tradução das perguntas do BRFSS para textos que um médico entende.

A LLM recebe estes textos, e não os códigos numéricos do dataset. Sem isso, ela teria
de adivinhar, por exemplo, que Age = 9 é uma faixa etária e não uma idade.
"""
NOMES = {
    "HighBP": "Pressão alta",
    "HighChol": "Colesterol alto",
    "CholCheck": "Exame de colesterol nos últimos 5 anos",
    "BMI": "Índice de massa corporal (IMC)",
    "Smoker": "Fumou ao menos 100 cigarros na vida",
    "Stroke": "Histórico de AVC",
    "HeartDiseaseorAttack": "Doença cardíaca ou infarto",
    "PhysActivity": "Atividade física no último mês",
    "Fruits": "Consome frutas diariamente",
    "Veggies": "Consome vegetais diariamente",
    "HvyAlcoholConsump": "Consumo pesado de álcool",
    "AnyHealthcare": "Tem cobertura de saúde",
    "NoDocbcCost": "Deixou de ir ao médico por custo no último ano",
    "GenHlth": "Saúde geral autoavaliada",
    "MentHlth": "Dias com saúde mental ruim no último mês",
    "PhysHlth": "Dias com saúde física ruim no último mês",
    "DiffWalk": "Dificuldade para caminhar",
    "Sex": "Sexo",
    "Age": "Faixa etária",
    "Education": "Escolaridade",
    "Income": "Renda familiar anual",
}

CATEGORIAS = {
    "Sex": {0: "feminino", 1: "masculino"},
    "GenHlth": {1: "excelente", 2: "muito boa", 3: "boa", 4: "regular", 5: "ruim"},
    "Age": {1: "18 a 24 anos", 2: "25 a 29 anos", 3: "30 a 34 anos", 4: "35 a 39 anos",
            5: "40 a 44 anos", 6: "45 a 49 anos", 7: "50 a 54 anos", 8: "55 a 59 anos",
            9: "60 a 64 anos", 10: "65 a 69 anos", 11: "70 a 74 anos", 12: "75 a 79 anos",
            13: "80 anos ou mais"},
    "Education": {1: "sem escolaridade formal", 2: "ensino fundamental", 3: "ensino médio incompleto",
                  4: "ensino médio completo", 5: "superior incompleto ou técnico", 6: "superior completo"},
    "Income": {1: "menos de US$ 10 mil", 2: "US$ 10 mil a 15 mil", 3: "US$ 15 mil a 20 mil",
               4: "US$ 20 mil a 25 mil", 5: "US$ 25 mil a 35 mil", 6: "US$ 35 mil a 50 mil",
               7: "US$ 50 mil a 75 mil", 8: "US$ 75 mil ou mais"},
}

# Fatores que a análise da Fase 1 mostrou serem fáceis de interpretar errado
OBSERVACOES = {
    "CholCheck": "Reflete acesso ao diagnóstico, não risco: quem não faz exames pode ter a doença sem saber.",
    "HvyAlcoholConsump": "Não é proteção: quem já tem o diagnóstico tende a reduzir o álcool.",
    "AnyHealthcare": "Reflete acesso ao diagnóstico, não risco.",
    "NoDocbcCost": "Reflete acesso ao diagnóstico, não risco.",
    "Income": "Associação social, não causa.",
    "Education": "Associação social, não causa.",
}

# Válidas só para um valor específico
OBSERVACOES_DO_VALOR = {
    ("GenHlth", 3): "\"Boa\" é o nível do meio da escala: excelente, muito boa, boa, regular e ruim.",
}


def observar(codigo: str, valor) -> str | None:
    """Observação que acompanha o fator, se houver."""
    return OBSERVACOES_DO_VALOR.get((codigo, int(valor)), OBSERVACOES.get(codigo))


def descrever(codigo: str, valor) -> str:
    """Texto do valor respondido pelo paciente."""
    valor = int(valor)
    if codigo in CATEGORIAS:
        return CATEGORIAS[codigo][valor]
    if codigo == "BMI":
        return str(valor)
    if codigo in ("MentHlth", "PhysHlth"):
        return f"{valor} de 30 dias"
    return "sim" if valor else "não"
