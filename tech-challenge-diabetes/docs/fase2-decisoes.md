# Fase 2: o que foi feito e por quê

Situação em 01/01/2027. Os 14 experimentos planejados do algoritmo genético (AG) estão completos. As explicações com LLM passaram pelo teste inicial com o Llama. O que falta está no [plano de execução](fase2-plano.md).

**Algoritmo escolhido:** AG geracional com elitismo e codificação mista (real e binária). O motivo está na [seção 4](#4-algoritmo-genético-escolhido).

**Resultado até aqui:** na configuração `refinamento`, o AG reduziu o questionário de 21 para 14 a 16 perguntas, com o mesmo desempenho da Fase 1 na validação. Ele superou a busca aleatória nas 3 sementes. Falta confirmar no conjunto de teste.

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

## 4. Algoritmo genético escolhido

**Decisão:** um **algoritmo genético geracional com elitismo e codificação mista**, com implementação própria em `src/genetico/`.

| Parte do nome | O que significa aqui |
|---|---|
| Geracional | A cada geração, os filhos substituem a população inteira, exceto a elite |
| Com elitismo | Os 2 melhores indivíduos passam direto para a geração seguinte |
| Codificação mista | Cada indivíduo tem números reais, para os hiperparâmetros, e um vetor binário, para as perguntas. Na Random Forest e na Regressão Logística, só a parte real é usada |

### Por que este algoritmo

1. **O problema mistura dois tipos de decisão.** Ajustar hiperparâmetros é uma busca em valores contínuos ou inteiros. Escolher perguntas é ligar ou desligar. A codificação mista trata cada parte com operadores próprios, na mesma busca.
2. **As duas decisões dependem uma da outra.** Os melhores hiperparâmetros para 21 perguntas podem não ser os melhores para 15. Por isso são otimizados juntos, e não em etapas separadas.
3. **Avaliar é caro.** Cada avaliação treina 3 modelos, e o orçamento é de 200 por execução. O elitismo garante que uma boa solução já paga não se perca.
4. **Não há gradiente.** A PR-AUC da validação cruzada não pode ser derivada em relação aos hiperparâmetros nem às perguntas. O AG só precisa da nota de cada candidato.
5. **É simples de explicar e de verificar.** O enunciado pede seleção, cruzamento e mutação, e cada um é uma função pequena com testes.

### Como funciona uma execução

1. Sorteia a população inicial e avalia todos os indivíduos.
2. Separa os 2 melhores (elite).
3. Para cada filho, escolhe dois pais, cada um por torneio de 3.
4. Cruza os pais, aplica a mutação e, se preciso, religa perguntas até o mínimo de 5.
5. Avalia os filhos. Elite e filhos formam a nova geração.
6. Repete a partir do passo 2 até gastar as 200 avaliações.

Com esse orçamento, são cerca de 24 gerações em `refinamento`, 10 em `equilibrado` e 5 em `exploracao`, além da população inicial.

### Alternativas consideradas

| Alternativa | Por que não foi escolhida |
|---|---|
| AG canônico, todo em binário | Representar uma taxa de aprendizado em bits exige fixar a precisão, e a mudança de um único bit pode causar um salto grande no valor |
| AG de estado estacionário, que troca 1 ou 2 indivíduos por vez | Também serviria. O geracional dá gerações bem definidas, mais fáceis de registrar, comparar e mostrar em gráfico |
| NSGA-II, com dois objetivos separados | Evitaria fixar a penalidade de 0,01 e mostraria várias combinações de PR-AUC e número de perguntas. Mas entrega um conjunto de soluções, e precisamos de um modelo final e de uma nota única para comparar com a busca aleatória. É a evolução mais natural deste trabalho |
| Modelo de ilhas, com várias populações | Dividir 200 avaliações entre populações deixaria cada uma pequena demais |

**Limite desta escolha:** ela se baseia nas características do problema. Não testamos as alternativas acima. O que os experimentos medem é se este AG supera a busca aleatória e como ele responde a três configurações.

As seções 5 a 7 detalham a codificação, os operadores e a função fitness.

## 5. Codificação genética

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

## 6. Operadores genéticos

Arquivo: `src/genetico/operadores.py`

| Operador | Escolha | Motivo |
|---|---|---|
| Seleção | Torneio de 3 | Depende só da ordem das notas. Os fitness são muito próximos (0,42 a 0,43), e a roleta quase não distinguiria os indivíduos |
| Cruzamento dos hiperparâmetros | Aritmético: média ponderada, com peso sorteado por gene | São valores contínuos, e o filho explora a região entre os pais |
| Cruzamento das perguntas | Uniforme: cada pergunta vem de um dos pais | A ordem das perguntas não tem significado, então cortes em pontos fixos não fariam sentido |
| Mutação dos hiperparâmetros | Ruído gaussiano, limitado a 0 e 1 | Permite sair da região entre os pais, com mudanças pequenas mais frequentes |
| Mutação das perguntas | Liga ou desliga | Permite testar a volta de uma pergunta já descartada |
| Elitismo | Os 2 melhores passam direto | A melhor solução nunca se perde |

**Por que não usar uma biblioteca, como o DEAP:** o enunciado pede a implementação dos operadores. O código próprio também é mais fácil de explicar no relatório e no vídeo.

## 7. Função fitness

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

## 8. Separação dos dados

| Conjunto | Uso na Fase 2 |
|---|---|
| Treino (70%) | Busca do AG, com validação cruzada |
| Validação (15%) | Escolha do limiar e comparação entre experimentos |
| Teste (15%) | Ainda não usado para avaliar os modelos otimizados. Reservado para a comparação final |

**Motivo:** o AG testa centenas de candidatos. Se visse o teste, escolheria o que se ajusta a ele por acaso, e o resultado final seria otimista.

### Comparação final

Arquivo: `src/comparacao_final.py`

| Decisão | Motivo |
|---|---|
| Por padrão, só ensaia na validação. O teste exige a opção `--abrir-teste` | Ninguém abre o teste por engano |
| Só pode ser aberto uma vez, com todos os experimentos prontos | Impede escolher ou ajustar o modelo depois de ver o resultado |
| Os três modelos são comparados, original e otimizado | O enunciado pede a comparação com os modelos originais |
| Intervalo de 95% das diferenças, reamostrando os mesmos pacientes | Mostra se uma diferença pequena pode ser acaso |
| Recall por sexo e renda nas duas versões | Mostra se retirar perguntas prejudicou algum grupo |

O teste já foi usado na Fase 1, para medir o modelo original. Ele não participou de nenhuma decisão da Fase 2.

## 9. Busca aleatória como referência

Arquivo: `src/genetico/algoritmo.py`

O AG e a busca aleatória recebem o mesmo orçamento, de 200 avaliações.

**Motivo:** melhorar em relação à Fase 1 não prova que o AG é útil, porque testar 200 combinações quaisquer também ajuda. A pergunta certa é se a evolução supera o sorteio com o mesmo custo.

## 10. Configurações dos experimentos

Arquivo: `src/otimizar.py`

| Configuração | População | Mutação | Cruzamento | O que testa | Situação |
|---|---|---|---|---|---|
| `refinamento` | 10 | 5% | 90% | Muitas gerações, refinando boas soluções | Feito, 3 sementes |
| `equilibrado` | 20 | 15% | 90% | Meio-termo | Feito, 3 sementes |
| `exploracao` | 40 | 30% | 70% | Diversidade, com poucas gerações | Feito, 3 sementes |
| `aleatoria` | — | — | — | Referência sem evolução | Feito, 3 sementes |

As três configurações do AG cobrem o mínimo de 3 experimentos exigido. A configuração `rapido`, com 20 avaliações, serve só para testar a instalação.

Todas as execuções comparadas rodaram no mesmo computador. Os dois primeiros experimentos foram refeitos por isso: entre máquinas, o XGBoost dá resultados um pouco diferentes, e a busca pode seguir outro caminho.

## 11. Resultados até o momento

XGBoost, média ± desvio padrão de 3 sementes:

| Configuração | Fitness | PR-AUC (valid. cruzada) | Perguntas | PR-AUC (validação) | Alarmes falsos por 1.000 |
|---|---|---|---|---|---|
| Fase 1 | 0,4231 | 0,4331 | 21 | 0,4449 | 375 |
| **AG `refinamento`** | **0,4273 ± 0,0001** | 0,4343 ± 0,0006 | **14,7 ± 1,2** | 0,4451 ± 0,0011 | 375 ± 2 |
| AG `equilibrado` | 0,4258 ± 0,0002 | 0,4338 ± 0,0004 | 16,7 ± 0,6 | 0,4445 ± 0,0017 | 378 ± 3 |
| Busca aleatória | 0,4249 ± 0,0006 | 0,4348 ± 0,0008 | 20,7 ± 0,6 | 0,4469 ± 0,0015 | 377 ± 2 |
| AG `exploracao` | 0,4244 ± 0,0008 | 0,4325 ± 0,0018 | 17,0 ± 3,5 | 0,4434 ± 0,0018 | 378 ± 4 |

**AG contra busca aleatória, na mesma semente:** `refinamento` venceu 3 de 3, `equilibrado` venceu 3 de 3 com margem menor, e `exploracao` perdeu as 3.

**Outros modelos**, com 1 semente de `equilibrado` e sem seleção de perguntas:

| Modelo | Versão | Fitness | PR-AUC (validação) | Alarmes falsos por 1.000 |
|---|---|---|---|---|
| Random Forest | Fase 1 | 0,4192 | 0,4388 | 382 |
| Random Forest | Otimizada | 0,4206 | 0,4406 | 384 |
| Regressão Logística | Fase 1 | 0,4019 | 0,4256 | 386 |
| Regressão Logística | Otimizada | 0,4029 | 0,4265 | 390 |

Não houve ganho prático em nenhum dos dois. O XGBoost continua sendo o melhor dos três, mesmo com menos perguntas.

### Candidato a modelo final

Pelo critério proposto, de maior fitness, é o `refinamento` com semente 2: fitness de 0,4274 e **14 perguntas**. Saem histórico de AVC, atividade física, frutas, vegetais, cobertura de saúde, deixar de ir ao médico por custo e dias de saúde mental ruim.

A diferença para as outras duas sementes de `refinamento` é mínima (0,4271 e 0,4273). O grupo deve confirmar o critério **antes** de abrir o conjunto de teste.

### Perguntas mais estáveis

Dez perguntas foram mantidas nas 9 execuções do AG: pressão alta, colesterol alto, doença cardíaca, consumo pesado de álcool, sexo, saúde geral, idade, renda, IMC e dias de saúde física ruim. Saúde mental foi a mais descartada, em 8 das 9, seguida de frutas, em 7.

### Como os experimentos são comparados

Arquivo: `src/comparar.py`. O resultado fica em [`reports/comparacao_ag.md`](../reports/comparacao_ag.md) e pode ser refeito a qualquer momento.

| Decisão | Motivo |
|---|---|
| Média e desvio padrão entre sementes | Uma única execução pode ter sido sorte |
| AG e busca aleatória comparados na mesma semente, com número de vitórias | Mostra se a vantagem se repete. Com 3 sementes, é uma tendência, e não um teste estatístico |
| Execuções com orçamento, penalidade ou amostra diferentes são recusadas | A comparação só é justa nas mesmas condições |
| Lista das execuções que faltam no topo do relatório | Evita tirar conclusões de um resultado parcial |
| Contagem de quantas execuções mantiveram cada pergunta | Mostra quais perguntas são estáveis e quais saíram por acaso |

### Como interpretar

- **O AG é útil quando refina, e não quando explora.** Com 200 avaliações, `refinamento` faz 24 gerações e `exploracao`, só 5. Além disso, a mutação de 30% troca em média 6 das 21 perguntas de cada filho, o que tende a desfazer boas combinações.
- **O ganho vem principalmente do questionário menor.** Dos 0,0042 de melhora do `refinamento` sobre a Fase 1, cerca de 0,0030 vêm das perguntas a menos e 0,0012, da PR-AUC.
- **A busca aleatória prevê tão bem quanto o AG, mas não encurta o questionário.** Ela terminou com 20 ou 21 perguntas. O AG chegou ao mesmo nível de previsão com cerca de 6 a menos.
- **O peso dos positivos mudou, e com ele o limiar.** O score não é uma probabilidade e não deve ser comparado entre modelos.
- **Uma pergunta retirada não é um fator sem importância clínica.** O modelo apenas não precisou dela, porque outras respostas trazem informação parecida. O histórico de AVC é um exemplo.

### Limitações

1. São 3 sementes por configuração. A vantagem do `refinamento` se repetiu em todas, mas isso não é um teste estatístico.
2. A renda foi mantida, mas o efeito das perguntas retiradas sobre a diferença de recall por renda ainda não foi medido. Na Fase 1, ela era de 94,0% na renda baixa contra 83,9% na alta.
3. As limitações dos dados da Fase 1 continuam valendo, como o autorrelato e o viés de acesso ao diagnóstico.

## 12. Logging e monitoramento

Arquivo: `src/logs.py`

Cada geração é registrada no terminal, em formato legível, e em `reports/logs/`, com um objeto JSON por linha.

**Motivo:** o enunciado pede monitoramento e logging. O formato JSON permite gerar as curvas de evolução sem interpretar texto. Os logs não são versionados, mas o histórico de cada geração também fica no JSON do experimento, que é.

## 13. Testes automatizados

São 138 testes, executados com `pytest` em menos de 10 segundos, sem internet nem chave de acesso.

| Arquivo | O que verifica |
|---|---|
| `tests/test_genetico.py` | Codificação, operadores e laço evolutivo, incluindo um problema de ótimo conhecido, o orçamento exato e a repetição com a mesma semente |
| `tests/test_modelos.py` | Pré-processamento, separação dos dados, fitness, os três modelos, logging e um experimento completo |
| `tests/test_comparar.py` | Médias, comparação por semente, escolha do candidato, execuções faltantes e geração do relatório |
| `tests/test_comparacao_final.py` | Ensaio sem usar o teste, abertura única, modelo salvo e intervalos das diferenças |
| `tests/test_explicacao.py` | Entrada da LLM, igualdade com o SHAP, verificação das respostas, prompts, nova tentativa e texto padrão |
| `tests/test_adapters.py` | Pedido e resposta de cada LLM, erros do provedor, novas tentativas e proteção da chave |
| `tests/test_avaliar_llm.py` | Sorteio dos pacientes, retomada, planilha sem identificação, notas e relatório |

**Por que dados sintéticos:** os testes ficam rápidos e não dependem do CSV. Uma falha aponta para o código, não para os dados.

**Problema encontrado:** as mensagens finais do experimento não apareciam no log, porque `python -m` muda o nome do módulo para `__main__`. Foi corrigido, e há um teste para isso.

## 14. Ambiente

**Decisão:** `venv` com `requirements-dev.txt`, em vez de Poetry ou Pipenv.

**Motivo:** o enunciado aceita os três. A Fase 1 já usa `requirements.txt`, inclusive no Docker, e trocar de ferramenta não traria ganho no prazo.

As explicações com LLM acrescentaram duas dependências a `requirements.txt`: `pydantic`, para validar os formatos, e `httpx`, para chamar a API.

## 15. Explicações com LLM

Pasta: `src/explicacao/`

**Princípio:** o código calcula e a LLM apenas explica. Ela recebe a decisão pronta e nunca vê o modelo nem as respostas que não pesaram no resultado.

```
paciente → Triagem (score, limiar, SHAP) → entrada em português → LLM
                                                                   ↓
                          explicação ← aprovada? ← verificação automática
                                           ↓ não
                              1 nova tentativa → texto padrão
```

### O que a LLM recebe (`entrada.py` e `rotulos.py`)

| Decisão | Motivo |
|---|---|
| Valores traduzidos: `Age = 9` vira "60 a 64 anos" | Sem isso, a LLM teria de adivinhar os códigos do dataset |
| No máximo 5 fatores que aumentam e 3 que reduzem o score, cada um com ao menos 3% do peso total | O médico precisa do essencial, e fatores mínimos convidam a LLM a dar importância ao que não tem |
| Peso em palavras (forte, moderado, leve), e não o valor SHAP | O número não tem significado clínico, e a LLM poderia apresentá-lo como porcentagem de risco |
| Observação nos fatores fáceis de interpretar errado | O álcool aparece como redutor, mas não protege. Não ter feito exame de colesterol reduz o score, mas essa pessoa pode ter a doença sem saber. Saúde "boa" pode elevar o score, porque é o nível do meio da escala |
| Aviso de caso limítrofe, a menos de 0,05 do limiar | Nesses casos, uma resposta diferente poderia mudar a decisão |
| SHAP calculado pelo próprio XGBoost | Dá os mesmos valores da biblioteca `shap`, conferidos em teste, e dispensa carregá-la na API |

Os cortes de peso (15% para forte, 7% para moderado e 3% de mínimo) e a margem de 0,05 são escolhas nossas, que o grupo pode ajustar.

### Prompts (`prompts.py`)

| Versão | Conteúdo | O que permite medir |
|---|---|---|
| `v1` | Tarefa e formato | Ponto de partida |
| `v2` | `v1` + público e 11 regras clínicas | Efeito das regras |
| `v3` | `v2` + dois exemplos resolvidos, um deles de paciente não sinalizado | Efeito dos exemplos |

**Motivo:** cada versão acrescenta uma técnica à anterior, então a diferença nas notas mostra o efeito dela. Enquanto não houver avaliação, a versão padrão é a `v2`.

As instruções vão separadas dos dados do paciente, em mensagens diferentes. Assim os dados não se misturam às regras.

### Verificação automática (`saida.py`)

Uma resposta só é aceita se passar em todas as regras:

- Segue o formato JSON combinado.
- Cita todos os fatores da entrada, e só eles, do lado certo.
- Repete sem alterar o valor de cada fator.
- Só cita números que estão na entrada.
- Não fala em probabilidade, não afirma diagnóstico e não sugere tratamento.
- Não dispensa exames nem trata um fator como causa ou proteção.
- Avisa no resumo quando o caso está próximo do limiar.

**Motivo:** pedir no prompt não garante o comportamento. Se a resposta for reprovada, a LLM recebe os motivos e tem mais uma chance. Se falhar de novo ou estiver fora do ar, o médico recebe um texto montado por código.

As regras de cobertura, valor, dispensa de exames e caso limítrofe surgiram do [teste inicial com o Llama](fase2-avaliacao-llm.md#7-teste-inicial-e-ajustes).

**O texto final mostra o valor recebido ao lado de cada fator**, tirado da entrada e não da LLM. Se a explicação inverter um fato, a contradição fica visível para o médico.

**Limites:** as expressões proibidas são uma lista e não cobrem todas as formas de dizer a mesma coisa. Também pode haver reprovação indevida, como em "não confirma que o paciente tem diabetes". Por isso a avaliação humana continua necessária.

**O aviso de que não é um diagnóstico é escrito pelo código**, e não pela LLM, para nunca faltar nem mudar de sentido.

### Porta e adapters (`adapters/`)

**Decisão:** uma porta única, `ClienteLLM`, e um adapter para cada LLM: Llama, GPT e Claude.

**Motivo:** o grupo vai comparar as três. Com a porta, todas passam pelos mesmos prompts e pela mesma verificação, e cada integrante trabalha no seu adapter. Trocar a LLM do sistema é mudar a opção `--llm`.

Falha de acesso e resposta ruim são tratadas de forma diferente. Na primeira, o texto padrão entra na hora. Na segunda, a LLM tem uma chance de corrigir. Essa separação também impede que uma queda de rede conte contra um modelo na avaliação.

O método e os resultados da comparação estão em [avaliação das LLMs](fase2-avaliacao-llm.md).

### Privacidade

- O log registra origem, tempo e motivos de reprovação, mas não as respostas do paciente nem o texto completo. Um motivo pode citar um trecho curto ou o código de um fator.
- A chave de acesso não aparece em mensagens de erro, e `.env` está no `.gitignore`.
- Os dados são públicos e anônimos. Com pacientes reais, enviar respostas a um provedor externo exigiria análise da LGPD.

### O que ainda não foi feito

1. A avaliação com as três LLMs ainda não foi executada. Os testes usam respostas simuladas.
2. Falta o resumo dos resultados gerais do modelo para a gestão médica.
3. As explicações só funcionam com o XGBoost, que é o modelo final.
