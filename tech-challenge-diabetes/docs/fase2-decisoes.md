# Fase 2: o que foi feito e por quê

Situação em 26/12/2026. O algoritmo genético (AG) roda do início ao fim e os dois primeiros experimentos estão salvos. O que falta está no [plano de execução](fase2-plano.md).

**Resultado até aqui:** o AG reduziu o questionário de 21 para 15 perguntas, com o mesmo desempenho da Fase 1 na validação. O resultado vem de uma única semente e ainda precisa ser repetido.

## 1. Escolha do projeto

**Decisão:** Projeto 1, otimização dos modelos de diagnóstico.

**Motivos:**

- Reaproveita dados, código, métricas e SHAP da Fase 1. O Projeto 2 (rotas) começaria quase do zero.
- Cabe no prazo de 19/01/2027. Estimamos cerca de 6 semanas para o Projeto 2, e havia 25 dias.
- Prepara o assistente médico da Fase 3, como pede o enunciado.

**O que perdemos com isso:** o Projeto 2 teria um ganho do AG mais visível e um vídeo mais visual.

## 2. Teste de viabilidade

Antes de escrever o código definitivo, medimos quanto um AG melhoraria o XGBoost otimizando apenas a PR-AUC. Foram 72 avaliações com um script descartável, que não está no repositório.

| Na validação | Fase 1 | AG, só PR-AUC |
|---|---|---|
| PR-AUC | 0,444 | 0,447 |
| Precisão com recall de 90% | 26,6% | 26,8% |
| Alarmes falsos por 1.000 pacientes | 378 | 374 |

**Conclusão:** o ganho existe, mas não tem relevância prática. Isso reforça a conclusão da Fase 1 de que o limite está nos dados autorrelatados, e não no modelo.

**Decisão:** dar ao AG um segundo objetivo, usar menos perguntas. Um questionário mais curto é um benefício concreto para a triagem.

**Alternativa adiada:** incluir no fitness a diferença de recall entre faixas de renda. Pelo prazo, ela será apenas medida e relatada.

## 3. Reprodução da Fase 1

Executamos `python -m src.train` com as versões fixadas em `requirements.txt`, em Python 3.12. Os números do README se repetiram, entre eles recall de 0,898 e PR-AUC de 0,435 no teste.

**Motivo:** sem uma referência confiável, não dá para atribuir uma diferença ao AG. Os arquivos da Fase 1 em `src/` não foram alterados.

## 4. Codificação genética

Arquivo: `src/genetico/genes.py`

| Decisão | Motivo |
|---|---|
| Cada hiperparâmetro é um gene entre 0 e 1, convertido para a escala real só na avaliação | Cruzamento e mutação funcionam igual para todos, mesmo com escalas muito diferentes |
| Escala logarítmica para taxa de aprendizado, regularização e pesos | Nesses parâmetros, ir de 0,01 para 0,02 importa tanto quanto ir de 0,1 para 0,2 |
| As perguntas são um vetor de liga/desliga | É a representação natural para "entra ou não entra" |
| Mínimo de 5 perguntas, com reparo automático | Evita questionários inviáveis sem descartar o indivíduo |
| População inicial com questionários de tamanhos variados | Sorteando cada pergunta com 50% de chance, quase todos começariam com 10 ou 11 perguntas |

### Hiperparâmetros por modelo

Arquivo: `src/genetico/modelos.py`

| Modelo | Genes | Seleciona perguntas? |
|---|---|---|
| XGBoost | 9: árvores, taxa de aprendizado, profundidade, peso mínimo por folha, duas amostragens, `reg_lambda`, `gamma` e peso dos positivos | Sim |
| Random Forest | 5: árvores, profundidade, mínimo por folha, `max_features` e peso dos positivos | Não |
| Regressão Logística | 2: `C` e peso dos positivos | Não |

- **Seleção de perguntas só no XGBoost:** ele é o modelo final da Fase 1. Restringir a busca reduz o custo dos outros dois.
- **Peso dos positivos como gene:** a Fase 1 fixava esse peso em 5,55, a razão entre as classes. Agora o AG pode ajustá-lo.

## 5. Operadores genéticos

Arquivo: `src/genetico/operadores.py`

| Operador | Escolha | Motivo |
|---|---|---|
| Seleção | Torneio de 3 | Depende só da ordem das notas. Os fitness são muito próximos (0,42 a 0,43), e a roleta quase não distinguiria os indivíduos |
| Cruzamento dos hiperparâmetros | Média ponderada, com peso sorteado por gene | São valores contínuos, e o filho explora a região entre os pais |
| Cruzamento das perguntas | Uniforme: cada pergunta vem de um dos pais | A ordem das perguntas não tem significado, então cortes em pontos fixos não fariam sentido |
| Mutação dos hiperparâmetros | Ruído gaussiano, limitado a 0 e 1 | Permite sair da região entre os pais, com mudanças pequenas mais frequentes |
| Mutação das perguntas | Liga ou desliga | Permite testar a volta de uma pergunta já descartada |
| Elitismo | Os 2 melhores passam direto | A melhor solução nunca se perde |

**Por que não usar uma biblioteca, como o DEAP:** o enunciado pede a implementação dos operadores. O código próprio também é mais fácil de explicar no relatório e no vídeo.

## 6. Função fitness

Arquivo: `src/genetico/fitness.py`

```
fitness = PR-AUC média em 3 dobras − 0,01 × (perguntas usadas / 21)
```

| Decisão | Motivo |
|---|---|
| PR-AUC, e não acurácia | Só 15% são diabéticos. Um modelo que nunca detecta ninguém tem 84,7% de acurácia |
| PR-AUC, e não recall | O recall depende do limiar: basta baixá-lo para chegar a 100%. O limiar continua sendo escolhido depois, para recall de 90% |
| Validação cruzada de 3 dobras, sempre as mesmas | Todos os candidatos são comparados nos mesmos dados, como na busca da Fase 1 |
| Penalidade de 0,01 | Retirar uma pergunta compensa se a PR-AUC cair menos de 0,0005. É uma escolha nossa, ajustável com `--penalidade` |
| Cache de resultados | Candidatos repetidos não são treinados de novo |

## 7. Separação dos dados

| Conjunto | Uso na Fase 2 |
|---|---|
| Treino (70%) | Busca do AG, com validação cruzada |
| Validação (15%) | Escolha do limiar e comparação entre experimentos |
| Teste (15%) | Ainda não usado para avaliar os modelos otimizados. Reservado para a comparação final |

**Motivo:** o AG testa centenas de candidatos. Se visse o teste, escolheria o que se ajusta a ele por acaso, e o resultado final seria otimista.

## 8. Busca aleatória como referência

Arquivo: `src/genetico/algoritmo.py`

O AG e a busca aleatória recebem o mesmo orçamento, de 200 avaliações.

**Motivo:** melhorar em relação à Fase 1 não prova que o AG é útil, porque testar 200 combinações quaisquer também ajuda. A pergunta certa é se a evolução supera o sorteio com o mesmo custo.

## 9. Configurações dos experimentos

Arquivo: `src/otimizar.py`

| Configuração | População | Mutação | Cruzamento | O que testa | Situação |
|---|---|---|---|---|---|
| `refinamento` | 10 | 5% | 90% | Muitas gerações, refinando boas soluções | A fazer |
| `equilibrado` | 20 | 15% | 90% | Meio-termo | Feito, 1 semente |
| `exploracao` | 40 | 30% | 70% | Diversidade, com poucas gerações | A fazer |
| `aleatoria` | — | — | — | Referência sem evolução | Feito, 1 semente |

As três configurações do AG cobrem o mínimo de 3 experimentos exigido. A configuração `rapido`, com 20 avaliações, serve só para testar a instalação.

## 10. Resultados até o momento

XGBoost, semente 42, medido na validação (34.467 pacientes):

| Métrica | Fase 1 | Busca aleatória | AG `equilibrado` |
|---|---|---|---|
| Perguntas | 21 | 19 | **15** |
| PR-AUC | 0,444 | 0,446 | 0,444 |
| ROC-AUC | 0,820 | 0,822 | 0,820 |
| Precisão com recall de 90% | 26,6% | 26,5% | 26,6% |
| Alarmes falsos por 1.000 pacientes | 378 | 380 | 377 |
| Fitness (validação cruzada) | 0,4231 | 0,4248 | **0,4261** |

**Perguntas retiradas pelo AG:** `Smoker`, `Fruits`, `Veggies`, `AnyHealthcare`, `Income` e `MentHlth`.

### Como interpretar

- **O ganho vem quase todo do questionário menor.** Dos 0,0029 de melhora no fitness em relação à Fase 1, a PR-AUC responde por menos de 0,0001.
- **A busca aleatória teve PR-AUC um pouco maior, com 4 perguntas a mais.** O AG vence no critério combinado, não na capacidade de prever.
- **O limiar mudou de 0,357 para 0,195** porque o AG escolheu um peso menor para os positivos (2,4). O score não é uma probabilidade e não deve ser comparado entre modelos.
- **Uma pergunta retirada não é um fator sem importância clínica.** O modelo apenas não precisou dela, porque outras respostas trazem informação parecida.

### Limitações

1. Há uma única semente por configuração. A diferença para a busca aleatória pode ser acaso.
2. O efeito de retirar `Income` sobre a diferença de recall por renda ainda não foi medido. Na Fase 1, ela era de 94,0% na renda baixa contra 83,9% na alta.
3. As limitações dos dados da Fase 1 continuam valendo, como o autorrelato e o viés de acesso ao diagnóstico.

## 11. Logging e monitoramento

Arquivo: `src/logs.py`

Cada geração é registrada no terminal, em formato legível, e em `reports/logs/`, com um objeto JSON por linha.

**Motivo:** o enunciado pede monitoramento e logging. O formato JSON permite gerar as curvas de evolução sem interpretar texto. Os logs não são versionados, mas o histórico de cada geração também fica no JSON do experimento, que é.

## 12. Testes automatizados

São 29 testes, executados com `pytest` em menos de 10 segundos.

| Arquivo | O que verifica |
|---|---|
| `tests/test_genetico.py` | Codificação, operadores e laço evolutivo, incluindo um problema de ótimo conhecido, o orçamento exato e a repetição com a mesma semente |
| `tests/test_modelos.py` | Pré-processamento, separação dos dados, fitness, os três modelos, logging e um experimento completo |

**Por que dados sintéticos:** os testes ficam rápidos e não dependem do CSV. Uma falha aponta para o código, não para os dados.

**Problema encontrado:** as mensagens finais do experimento não apareciam no log, porque `python -m` muda o nome do módulo para `__main__`. Foi corrigido, e há um teste para isso.

## 13. Ambiente

**Decisão:** `venv` com `requirements-dev.txt`, em vez de Poetry ou Pipenv.

**Motivo:** o enunciado aceita os três. A Fase 1 já usa `requirements.txt`, inclusive no Docker, e trocar de ferramenta não traria ganho no prazo.
