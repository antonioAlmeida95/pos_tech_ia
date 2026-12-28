# Comparação dos experimentos do algoritmo genético

Gerado por `python -m src.comparar`. Não edite à mão: o arquivo é refeito a cada execução.

**Resultado parcial: faltam 12 de 14 execuções planejadas.** `xgboost` `refinamento` s42, `xgboost` `refinamento` s1, `xgboost` `refinamento` s2, `xgboost` `equilibrado` s1, `xgboost` `equilibrado` s2, `xgboost` `exploracao` s42, `xgboost` `exploracao` s1, `xgboost` `exploracao` s2, `xgboost` `aleatoria` s1, `xgboost` `aleatoria` s2, `random_forest` `equilibrado` s42, `regressao_logistica` `equilibrado` s42.

Valores em média ± desvio padrão entre sementes; sem desvio quando há uma só. As métricas de validação usam o limiar de recall de 90%. O conjunto de teste não foi usado.

## xgboost

Orçamento de 200 avaliações por execução.

| Configuração | Sementes | Fitness | PR-AUC (CV) | Perguntas | PR-AUC (val.) | Precisão (val., %) | Alarmes falsos por 1.000 |
|---|---|---|---|---|---|---|---|
| Fase 1 | — | 0,4231 | 0,4331 | 21 | 0,4442 | 26,6 | 378 |
| `equilibrado` | 1 | 0,4261 | 0,4332 | 15,0 | 0,4441 | 26,6 | 377 |
| `aleatoria` | 1 | 0,4248 | 0,4338 | 19,0 | 0,4459 | 26,5 | 380 |

![Evolução do fitness de xgboost](figures/fase2_evolucao_xgboost.png)

## O AG supera a busca aleatória?

Diferença de fitness na mesma semente. Positiva quando o AG foi melhor.

| Configuração | Vitórias do AG | Diferença média | Menor | Maior |
|---|---|---|---|---|
| `equilibrado` | 1 de 1 | 0,0013 | 0,0013 | 0,0013 |

Com até 3 sementes, isto indica uma tendência e não é um teste estatístico.

## Candidato a modelo final

Critério: maior fitness entre as execuções do AG no XGBoost feitas até agora.

- **Execução:** `equilibrado`, semente 42
- **Fitness:** 0,4261
- **Perguntas:** 15 de 21
- **Retiradas:** Fumou ao menos 100 cigarros na vida, Consome frutas diariamente, Consome vegetais diariamente, Tem cobertura de saúde, Renda familiar anual, Dias com saúde mental ruim no último mês
- **Hiperparâmetros:** `n_estimators` = 390, `learning_rate` = 0,047, `max_depth` = 5, `min_child_weight` = 23,918, `subsample` = 0,746, `colsample_bytree` = 0,590, `reg_lambda` = 0,172, `gamma` = 2,952, `peso_positivos` = 2,400

## Todas as execuções

| Modelo | Configuração | Semente | Fitness | PR-AUC (CV) | Perguntas | PR-AUC (val.) | Minutos |
|---|---|---|---|---|---|---|---|
| xgboost | `equilibrado` | 42 | 0,4261 | 0,4332 | 15 | 0,4441 | 13,2 |
| xgboost | `aleatoria` | 42 | 0,4248 | 0,4338 | 19 | 0,4459 | 14,6 |
