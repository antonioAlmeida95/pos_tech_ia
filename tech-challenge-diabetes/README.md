# Diagnóstico de Diabetes com Machine Learning — Tech Challenge Fase 1

Modelo de triagem que identifica pacientes com provável diabetes a partir de 21 indicadores de saúde, para apoiar o médico na decisão de solicitar exames de confirmação. O modelo não substitui o diagnóstico: o médico tem sempre a palavra final.

## Dataset

**CDC BRFSS 2015 — Diabetes Health Indicators** (253.680 respostas de uma pesquisa telefônica de saúde nos EUA, 21 indicadores).

- Download: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
- Arquivo usado: `diabetes_012_health_indicators_BRFSS2015.csv`, já incluído em `data/`

O grupo avaliou inicialmente um dataset de câncer de próstata, descartado por não conter sinal aprendível (ROC-AUC ≈ 0,5).

## Vídeo de demonstração

🎥 _Link do vídeo: (a incluir)_

## Como executar

Todos os comandos abaixo partem desta pasta (`tech-challenge-diabetes/`).

### Com Docker

```bash
docker build -t diabetes-ml .
docker run -p 8888:8888 diabetes-ml
```

Abra http://localhost:8888 e execute `notebooks/diabetes_diagnosis_final.ipynb` (Kernel → Restart & Run All).

### Sem Docker

```bash
pip install -r requirements.txt
jupyter lab                 # notebook com a análise completa
python -m src.train         # ou: pipeline completo pelo terminal
```

O script `src/train.py` treina e avalia o modelo sem o notebook e grava `reports/resultados.json` e `reports/modelo_final.joblib`. A execução completa leva cerca de 2 minutos.

### Google Colab
As constantes do projeto (caminhos, grupos de variáveis, semente aleatória) ficam em `src/config.py`, compartilhadas pelo notebook e pelo script `src/train.py`. Os caminhos são calculados a partir da raiz do repositório, então o notebook funciona tanto localmente quanto no contêiner Docker.

São necessários zipar os arquivos:

1. `src/__init__.py`
2. `src/config.py`
3. `data/diabetes_012_health_indicators_BRFSS2015.csv`

## Abordagem

1. **Exploração:** estatísticas descritivas, distribuições por classe e correlação de Spearman.
2. **Pré-processamento:** alvo binário (diabetes contra não diabetes/pré-diabetes), remoção de duplicatas, limitação do IMC em 60, pipeline com `ColumnTransformer`.
3. **Modelagem:** baseline, Regressão Logística, Random Forest e XGBoost, com peso nas classes para compensar o desbalanceamento (15% de positivos); busca de hiperparâmetros com validação cruzada.
4. **Limiar:** escolhido na validação para atingir recall de 90%.
5. **Interpretação:** importância de features, SHAP (global e por paciente) e odds ratios.
6. **Análise crítica:** desempenho por sexo e renda, limitações e uso prático.

## Resultados (conjunto de teste, 34.468 pacientes)

| Métrica | Valor |
|---|---|
| Recall | 0,898 |
| Precisão | 0,265 |
| F1 | 0,409 |
| ROC-AUC | 0,817 |
| PR-AUC | 0,435 |

O modelo detectou 4.726 dos 5.265 diabéticos do teste. A precisão baixa é uma escolha deliberada: em triagem, um alarme falso se resolve com um exame de glicemia, enquanto um diabético não detectado fica sem tratamento.

## Estrutura do repositório

```
tech-challenge-diabetes/
├── data/
│   ├── diabetes_012_health_indicators_BRFSS2015.csv   # dataset utilizado
│   └── prostate_cancer_prediction.csv                 # dataset avaliado e descartado
├── notebooks/
│   └── diabetes_diagnosis_final.ipynb                 # análise completa, já executada
├── src/
│   ├── __init__.py
│   ├── config.py          # caminhos, colunas e constantes
│   ├── preprocessing.py   # carga, limpeza, split e pré-processador
│   ├── evaluate.py        # métricas, pontos de operação, subgrupos
│   └── train.py           # pipeline completo pelo terminal
├── reports/
│   └── figures/           # gráficos gerados pelo notebook (versionados)
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── README.md
```

As figuras em `reports/figures/` são regeneradas a cada execução do notebook. Os arquivos `reports/resultados.json` e `reports/modelo_final.joblib` são criados ao rodar `python -m src.train` e não são versionados.

## Fase 2: otimização por algoritmo genético

O algoritmo genético (AG) busca os hiperparâmetros de cada modelo e, no XGBoost, também quais das 21 perguntas manter no questionário.

- [O que foi feito e por quê](docs/fase2-decisoes.md)
- [Avaliação das LLMs](docs/fase2-avaliacao-llm.md)
- [Plano de execução até a entrega](docs/fase2-plano.md)

### Preparar o ambiente (Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest
```

### Executar

```bash
python -m src.otimizar --config rapido                     # teste curto, 20 avaliações
python -m src.otimizar --config equilibrado                # experimento completo
python -m src.otimizar --config aleatoria                  # referência: busca aleatória
python -m src.otimizar --modelo random_forest --config equilibrado
python -m src.comparar                                     # tabelas e gráficos dos experimentos
python -m src.comparacao_final                             # ensaio da comparação final, na validação
```

Cada execução grava o experimento em `reports/experimentos/` e o log, com uma linha JSON por evento, em `reports/logs/`. Os logs e os testes `rapido` não são versionados. A comparação fica em [`reports/comparacao_ag.md`](reports/comparacao_ag.md).

### Experimentos

Todos usam 200 avaliações, para que a comparação seja justa.

| Configuração | População | Mutação | Cruzamento | Ideia |
|---|---|---|---|---|
| `refinamento` | 10 | 5% | 90% | Muitas gerações, refina as boas soluções |
| `equilibrado` | 20 | 15% | 90% | Meio-termo |
| `exploracao` | 40 | 30% | 70% | Mais diversidade, poucas gerações |
| `aleatoria` | — | — | — | Sorteio independente, sem evolução |

### Decisões

- **Algoritmo:** AG geracional com elitismo e codificação mista, real para os hiperparâmetros e binária para as perguntas. Foi escolhido porque otimiza os dois tipos de decisão na mesma busca e não perde as boas soluções, que são caras de avaliar. [Motivos e alternativas](docs/fase2-decisoes.md#4-algoritmo-genético-escolhido).
- **Codificação:** cada hiperparâmetro é um gene entre 0 e 1, convertido para a escala real só na avaliação. As perguntas são um vetor de liga/desliga, com no mínimo 5 ligadas.
- **Operadores:** seleção por torneio, cruzamento por média ponderada (hiperparâmetros) e uniforme (perguntas), mutação gaussiana e de troca, com elitismo.
- **Fitness:** `PR-AUC média (3 dobras) − 0,01 × perguntas usadas / 21`. Retirar uma pergunta compensa se a PR-AUC cair menos de 0,0005.
- **Dados:** a busca usa só o treino; a validação define o limiar e compara com a Fase 1. O teste fica reservado para a comparação final.

### Explicações com LLM

Transforma o resultado de uma triagem em um texto curto para o médico, a partir dos fatores do SHAP.

```bash
python -m src.explicacao.gerar --mostrar-prompt            # mostra o que seria enviado
python -m src.explicacao.gerar --llm llama --perfil limiar  # perfis: alto, limiar ou baixo
python -m src.explicacao.gerar --llm claude --indice 10     # um paciente específico
```

Há três LLMs disponíveis, cada uma com o seu adapter:

| `--llm` | Onde roda | Variáveis de ambiente |
|---|---|---|
| `llama` | No computador, pelo [Ollama](https://ollama.com) | Nenhuma obrigatória. Padrão: `llama3.1:8b` |
| `gpt` | API da OpenAI | `OPENAI_API_KEY` e `GPT_MODELO` |
| `claude` | API da Anthropic | `ANTHROPIC_API_KEY` e `CLAUDE_MODELO` |

Nunca coloque chaves no repositório. A comparação entre as três está em [avaliação das LLMs](docs/fase2-avaliacao-llm.md).

Cada resposta passa por uma verificação automática. Se a LLM falhar, for reprovada ou não estiver configurada, o sistema usa um texto padrão.

### Código

```
src/
├── otimizar.py            # linha de comando dos experimentos
├── comparar.py            # tabelas e gráficos dos experimentos
├── comparacao_final.py    # Fase 1 × otimizados, no conjunto de teste
├── avaliar_llm.py         # comparação entre as LLMs
├── logs.py                # logging no terminal e em JSON
├── genetico/
│   ├── genes.py           # codificação e decodificação
│   ├── operadores.py      # seleção, cruzamento e mutação
│   ├── algoritmo.py       # laço evolutivo e busca aleatória
│   ├── modelos.py         # espaço de busca e referência da Fase 1
│   └── fitness.py         # função fitness
└── explicacao/
    ├── rotulos.py         # perguntas e respostas em português
    ├── entrada.py         # score, decisão e fatores do SHAP
    ├── prompts.py         # três versões do prompt
    ├── adapters/          # acesso ao Llama, ao GPT e ao Claude
    ├── saida.py           # formato, verificação e texto padrão
    └── gerar.py           # linha de comando
tests/                     # testes automatizados (pytest)
```

## Equipe

| Nome | RM |
|---|---|
|Antonio Lucas de Almeida|rm378137|
|Arthur Gradim Givigir|rm378714|
|Fabrícia de Jesus Santos|rm378001|
|Pedro Couto Araújo Júnior|rm378221|
