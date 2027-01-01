# Comparação dos experimentos do algoritmo genético

Gerado por `python -m src.comparar`. Não edite à mão: o arquivo é refeito a cada execução.

Valores em média ± desvio padrão entre sementes; sem desvio quando há uma só. As métricas de validação usam o limiar de recall de 90%. O conjunto de teste não foi usado.

## random_forest

Orçamento de 200 avaliações por execução.

| Configuração | Sementes | Fitness | PR-AUC (CV) | Perguntas | PR-AUC (val.) | Precisão (val., %) | Alarmes falsos por 1.000 |
|---|---|---|---|---|---|---|---|
| Fase 1 | — | 0,4192 | 0,4292 | 21 | 0,4388 | 26,4 | 382 |
| `equilibrado` | 1 | 0,4206 | 0,4306 | 21,0 | 0,4406 | 26,3 | 384 |

![Evolução do fitness de random_forest](figures/fase2_evolucao_random_forest.png)

## regressao_logistica

Orçamento de 200 avaliações por execução.

| Configuração | Sementes | Fitness | PR-AUC (CV) | Perguntas | PR-AUC (val.) | Precisão (val., %) | Alarmes falsos por 1.000 |
|---|---|---|---|---|---|---|---|
| Fase 1 | — | 0,4019 | 0,4119 | 21 | 0,4256 | 26,2 | 386 |
| `equilibrado` | 1 | 0,4029 | 0,4129 | 21,0 | 0,4265 | 26,0 | 390 |

![Evolução do fitness de regressao_logistica](figures/fase2_evolucao_regressao_logistica.png)

## xgboost

Orçamento de 200 avaliações por execução.

| Configuração | Sementes | Fitness | PR-AUC (CV) | Perguntas | PR-AUC (val.) | Precisão (val., %) | Alarmes falsos por 1.000 |
|---|---|---|---|---|---|---|---|
| Fase 1 | — | 0,4231 | 0,4331 | 21 | 0,4449 | 26,7 | 375 |
| `refinamento` | 3 | 0,4273 ± 0,0001 | 0,4343 ± 0,0006 | 14,7 ± 1,2 | 0,4451 ± 0,0011 | 26,7 ± 0,1 | 375 ± 2 |
| `equilibrado` | 3 | 0,4258 ± 0,0002 | 0,4338 ± 0,0004 | 16,7 ± 0,6 | 0,4445 ± 0,0017 | 26,6 ± 0,2 | 378 ± 3 |
| `exploracao` | 3 | 0,4244 ± 0,0008 | 0,4325 ± 0,0018 | 17,0 ± 3,5 | 0,4434 ± 0,0018 | 26,6 ± 0,2 | 378 ± 4 |
| `aleatoria` | 3 | 0,4249 ± 0,0006 | 0,4348 ± 0,0008 | 20,7 ± 0,6 | 0,4469 ± 0,0015 | 26,7 ± 0,1 | 377 ± 2 |

![Evolução do fitness de xgboost](figures/fase2_evolucao_xgboost.png)

## O AG supera a busca aleatória?

Diferença de fitness na mesma semente. Positiva quando o AG foi melhor.

| Configuração | Vitórias do AG | Diferença média | Menor | Maior |
|---|---|---|---|---|
| `refinamento` | 3 de 3 | 0,0023 | 0,0016 | 0,0028 |
| `equilibrado` | 3 de 3 | 0,0009 | 0,0001 | 0,0016 |
| `exploracao` | 0 de 3 | -0,0006 | -0,0009 | -0,0004 |

Com até 3 sementes, isto indica uma tendência e não é um teste estatístico.

## Candidato a modelo final

Critério: maior fitness entre as execuções do AG no XGBoost.

- **Execução:** `refinamento`, semente 2
- **Fitness:** 0,4274
- **Perguntas:** 14 de 21
- **Retiradas:** Histórico de AVC, Atividade física no último mês, Consome frutas diariamente, Consome vegetais diariamente, Tem cobertura de saúde, Deixou de ir ao médico por custo no último ano, Dias com saúde mental ruim no último mês
- **Hiperparâmetros:** `n_estimators` = 400, `learning_rate` = 0,054, `max_depth` = 6, `min_child_weight` = 5,988, `subsample` = 0,925, `colsample_bytree` = 0,686, `reg_lambda` = 12,462, `gamma` = 1,864, `peso_positivos` = 1,296

## Perguntas mantidas

Perguntas mantidas em todas as execuções são as mais estáveis. Uma pergunta retirada não é um fator sem importância clínica: o modelo apenas não precisou dela.

![Execuções que mantiveram cada pergunta](figures/fase2_perguntas_mantidas.png)

## Todas as execuções

| Modelo | Configuração | Semente | Fitness | PR-AUC (CV) | Perguntas | PR-AUC (val.) | Minutos |
|---|---|---|---|---|---|---|---|
| random_forest | `equilibrado` | 42 | 0,4206 | 0,4306 | 21 | 0,4406 | 17,4 |
| regressao_logistica | `equilibrado` | 42 | 0,4029 | 0,4129 | 21 | 0,4265 | 1,9 |
| xgboost | `refinamento` | 1 | 0,4271 | 0,4338 | 14 | 0,4448 | 5,3 |
| xgboost | `refinamento` | 2 | 0,4274 | 0,4341 | 14 | 0,4442 | 8,6 |
| xgboost | `refinamento` | 42 | 0,4273 | 0,4349 | 16 | 0,4463 | 6,3 |
| xgboost | `equilibrado` | 1 | 0,4256 | 0,4337 | 17 | 0,4432 | 7,3 |
| xgboost | `equilibrado` | 2 | 0,4258 | 0,4334 | 16 | 0,4440 | 9,0 |
| xgboost | `equilibrado` | 42 | 0,4261 | 0,4342 | 17 | 0,4464 | 6,3 |
| xgboost | `exploracao` | 1 | 0,4252 | 0,4323 | 15 | 0,4424 | 8,2 |
| xgboost | `exploracao` | 2 | 0,4244 | 0,4344 | 21 | 0,4455 | 8,4 |
| xgboost | `exploracao` | 42 | 0,4236 | 0,4307 | 15 | 0,4422 | 8,4 |
| xgboost | `aleatoria` | 1 | 0,4256 | 0,4356 | 21 | 0,4482 | 8,4 |
| xgboost | `aleatoria` | 2 | 0,4248 | 0,4348 | 21 | 0,4472 | 8,7 |
| xgboost | `aleatoria` | 42 | 0,4245 | 0,4340 | 20 | 0,4452 | 8,7 |
