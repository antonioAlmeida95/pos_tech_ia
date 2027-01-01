# Fase 2: plano de execução

Atualizado em 01/01/2027. **Entrega em 19/01/2027, com envio planejado para 18/01.** O que já foi feito está em [decisões da Fase 2](fase2-decisoes.md).

O AG ficou pronto antes do previsto (05/01), e a estrutura da LLM também está adiantada. A folga vai para a avaliação das explicações.

**O que trava o andamento:** confirmar o critério do modelo final (etapa 2) e fazer o teste inicial do GPT e do Claude (etapa 3).

## Resumo

| # | Etapa | Período | Depende de | Situação |
|---|---|---|---|---|
| 0 | Revisão e decisões do grupo | 26/12 a 29/12 | — | Em andamento |
| 1 | Experimentos do AG | 27/12 a 02/01 | 0 | Concluída em 01/01 |
| 2 | Comparação final no teste | 03/01 a 05/01 | 1 | A fazer |
| 3 | Explicações com LLM | 26/12 a 07/01 | — | Teste inicial do Llama feito, faltam GPT e Claude |
| 4 | Avaliação das explicações | 08/01 a 10/01 | 2 e 3 | A fazer |
| 5 | API, Docker e monitoramento | 05/01 a 11/01 | 2 e 3 | A fazer |
| 6 | Relatório e diagrama | 02/01 a 14/01 | Resultados de cada etapa | A fazer |
| 7 | Vídeo | 13/01 a 16/01 | 5 e 6 | A fazer |
| 8 | Revisão final e envio | 17/01 a 18/01 | Todas | A fazer |

As etapas 1 e 3 podem andar ao mesmo tempo: a LLM começa com o modelo da Fase 1.

## Etapa 0: revisão e decisões (26/12 a 29/12)

- [x] Fazer o commit do AG na branch `feature/202612/fase-dois`.
- [ ] Revisar o código do AG e das explicações e rodar `pytest` em cada máquina.
- [ ] Definir a versão do GPT e do Claude e quem avalia cada uma. O Llama (`llama3.1:8b`) está com Antonio Lucas.
- [ ] Perguntar ao professor sobre a escalabilidade automática. O enunciado a exige no Projeto 1, mas trata a nuvem como opcional.
- [ ] Definir quem assume cada etapa.

### Escolha da LLM

O grupo vai comparar Llama, GPT e Claude e escolher pelo resultado. Cada integrante avalia uma. O método está em [avaliação das LLMs](fase2-avaliacao-llm.md).

**Pronto quando:** o código está no repositório e as três decisões estão registradas.

## Etapa 1: experimentos do AG (27/12 a 02/01)

- [x] Completar o XGBoost: 4 configurações × 3 sementes = 12 execuções.
- [x] Rodar a Regressão Logística com `equilibrado`.
- [x] Rodar a Random Forest com `equilibrado`.
- [x] Criar `src/comparar.py`, que lê os JSON e gera tabela, média, variação e curvas de evolução.
- [x] Rodar `python -m src.comparar` ao final e versionar `reports/comparacao_ag.md` e as figuras.

```powershell
# PowerShell, dentro de tech-challenge-diabetes e com o ambiente ativado
foreach ($s in 42, 1, 2) {
  foreach ($c in "refinamento", "equilibrado", "exploracao", "aleatoria") {
    if (-not (Test-Path "reports/experimentos/xgboost_${c}_s${s}.json")) {
      python -m src.otimizar --config $c --semente $s
    }
  }
}
python -m src.otimizar --modelo regressao_logistica --config equilibrado
python -m src.otimizar --modelo random_forest --config equilibrado
```

**Tempo medido** em um Ryzen 7 5800X: de 5 a 9 minutos por execução do XGBoost, 2 minutos na Regressão Logística e 17 minutos na Random Forest.

Se usarem `--amostra`, usem o mesmo valor em todas as execuções daquele modelo. O `comparar.py` recusa misturar condições diferentes.

**Pronto quando:** os 14 JSON estão versionados e `reports/comparacao_ag.md` não lista execuções faltando.

## Etapa 2: comparação final no teste (03/01 a 05/01)

- [ ] Confirmar o critério de escolha **antes** de abrir o teste. Proposta: maior fitness entre todas as execuções do AG no XGBoost. Por ela, o candidato é o `refinamento` com semente 2, de 14 perguntas.
- [x] Criar `src/comparacao_final.py` e ensaiar na validação.
- [ ] Abrir o teste, uma única vez, e versionar `reports/comparacao_final.md` e `.json`.

```powershell
python -m src.comparacao_final                  # ensaio, quantas vezes quiser: não usa o teste
python -m src.comparacao_final --abrir-teste    # definitivo, só depois de o grupo confirmar o critério
```

O modo definitivo treina os modelos, define o limiar na validação, mede no teste e compara o recall por sexo e renda. Também salva o modelo final em `reports/modelo_fase2.joblib`, que não é versionado. Ele se recusa a rodar se faltar algum experimento ou se o teste já tiver sido aberto.

**Atenção:** se o resultado no teste decepcionar, ele é relatado como está. Voltar a ajustar o modelo depois de ver o teste invalida a comparação.

**Pronto quando:** há uma tabela Fase 1 × otimizado com desempenho, perguntas e subgrupos.

## Etapa 3: explicações com LLM (26/12 a 07/01)

Estrutura criada em `src/explicacao/`, com os motivos em [decisões](fase2-decisoes.md#15-explicações-com-llm):

| Arquivo | Função |
|---|---|
| `rotulos.py` | Traduz perguntas e respostas para o português |
| `entrada.py` | Calcula score, decisão e principais fatores do SHAP |
| `prompts.py` | As 3 versões do prompt |
| `adapters/` | Acesso ao Llama, ao GPT e ao Claude por uma porta única |
| `saida.py` | Formato da resposta, verificação automática e texto padrão |
| `gerar.py` | Junta as partes e oferece a linha de comando |

- [x] Montar a entrada e testá-la com pacientes reais da base.
- [x] Escrever 3 prompts: instrução direta, com regras clínicas e com exemplo.
- [x] Definir a saída: resumo, fatores que aumentam o score, fatores que reduzem, próximo passo sugerido e aviso.
- [x] Verificar por código fatores, números, diagnóstico e prescrição.
- [x] Testar com um cliente falso, para o `pytest` não depender de internet nem de chave.
- [x] Fazer o teste inicial com o Llama e ajustar prompts, entrada e verificação.
- [x] Repetir o teste com o Llama na versão ajustada.
- [ ] Fazer o teste inicial com o GPT e o Claude, nos perfis `alto`, `limiar` e `baixo`.
- [ ] Fazer os últimos ajustes conforme os erros reais, **antes** de iniciar a etapa 4.
- [ ] Gerar um resumo dos resultados gerais do modelo para a gestão médica.

**Regras para a LLM:**

1. Explica o resultado, mas não calcula, não diagnostica e não prescreve.
2. Só cita fatores que estão na entrada.
3. Não apresenta o score como probabilidade, porque ele não é calibrado.
4. Não trata associação como causa.
5. Sempre lembra que a decisão é do médico.

A chave de acesso fica em variável de ambiente, nunca no repositório.

```powershell
python -m src.explicacao.gerar --llm llama --perfil alto --prompt v2
```

**Pronto quando:** os três perfis recebem explicações escritas pela LLM (`origem: llm`) com cada um dos prompts.

## Etapa 4: avaliação das explicações (08/01 a 10/01)

O método completo, os critérios e os comandos estão em [avaliação das LLMs](fase2-avaliacao-llm.md).

- [x] Criar os adapters de Llama, GPT e Claude e o script `src/avaliar_llm.py`.
- [x] Separar 30 pacientes, incluindo erros do modelo de triagem.
- [ ] Confirmar o critério de escolha e congelar os prompts, antes da primeira execução.
- [ ] Executar o Llama (90 respostas).
- [ ] Executar o GPT (90 respostas).
- [ ] Executar o Claude (90 respostas).
- [ ] Dar notas aos textos, com pelo menos duas pessoas, sem saber qual LLM escreveu cada um.
- [ ] Descrever o comportamento de cada LLM e justificar a escolha.

**Pronto quando:** o relatório não está parcial, e a seção 8 do documento de avaliação está preenchida.

## Etapa 5: API, Docker e monitoramento (05/01 a 11/01)

- [ ] Criar a API com FastAPI:

| Rota | Função |
|---|---|
| `POST /triagem` | Recebe as respostas e devolve score, decisão e fatores |
| `POST /explicacao` | O mesmo, com o texto da LLM |
| `GET /saude` | Indica se o serviço está no ar |
| `GET /metricas` | Volume, tempo de resposta, erros e proporção de sinalizados |

- [ ] Validar as entradas e registrar cada chamada, sem gravar as respostas do paciente.
- [ ] Criar a imagem Docker da API, mantendo a do notebook.
- [ ] Tratar a escalabilidade conforme a resposta do professor. Mínimo previsto: serviço sem estado, que pode ser replicado, e a estratégia documentada.

**Pronto quando:** a demonstração funciona na máquina de outro integrante, seguindo só o README.

## Etapa 6: relatório e diagrama (02/01 a 14/01)

O [documento de decisões](fase2-decisoes.md) já serve de base para a seção do AG. Itens exigidos no enunciado:

- [ ] Implementação do AG e resultados da otimização.
- [ ] Integração com a LLM: abordagem, prompts e avaliação da qualidade.
- [ ] Comparativo entre modelos originais e otimizados.
- [ ] Desafios enfrentados e soluções.
- [ ] Diagrama da arquitetura.
- [ ] Documentação da API.

**Pronto quando:** todos do grupo leram e aprovaram.

## Etapa 7: vídeo (13/01 a 16/01)

Limite de 15 minutos. Roteiro sugerido, com 13 minutos:

| Tempo | Conteúdo |
|---|---|
| 0 a 1 min | Problema e resultado principal |
| 1 a 5 min | Como o AG funciona e o que os experimentos mostraram |
| 5 a 7 min | Comparação com a Fase 1 |
| 7 a 11 min | Demonstração: paciente, score e explicação da LLM |
| 11 a 13 min | Arquitetura, limitações e próximos passos |

**Pronto quando:** está no YouTube ou Vimeo, público ou não listado, com o link no README.

## Etapa 8: revisão final e envio (17/01 a 18/01)

- [ ] Clonar o repositório em uma pasta nova e seguir o README do zero.
- [ ] Conferir se não há chaves ou senhas no repositório.
- [ ] Levar a branch para `develop` e `main`.
- [ ] Enviar em 18/01.

## Se o prazo apertar

Cortem nesta ordem:

1. Rota `/metricas`, mantendo o logging.
2. Terceiro prompt, avaliando só dois.
3. API, demonstrando por linha de comando ou notebook.

Não cortem o que o enunciado exige: 3 experimentos do AG, comparativo com a Fase 1, avaliação da LLM, testes, documentação, relatório e vídeo.

## Riscos

| Risco | Como tratar |
|---|---|
| O AG não superar a busca aleatória nas 3 sementes | Relatar com franqueza. O questionário menor continua sendo um resultado |
| Retirar perguntas piorar o recall de algum grupo | Medir na etapa 2 e discutir. O modelo com 21 perguntas segue como alternativa |
| A LLM inventar fatores | Validação por código e texto padrão em caso de falha |
| A LLM ficar fora do ar no vídeo | Guardar respostas prontas para a demonstração |
| A resposta sobre escalabilidade demorar | Seguir com o mínimo previsto na etapa 5 |
