# Fase 2: plano de execução

Atualizado em 26/12/2026. **Entrega em 19/01/2027, com envio planejado para 18/01.** O que já foi feito está em [decisões da Fase 2](fase2-decisoes.md).

O AG ficou pronto antes do previsto (05/01), e a estrutura da LLM também está adiantada. A folga vai para a repetição dos experimentos e para a avaliação das explicações.

**O que trava o andamento:** escolher a LLM (etapa 0) e rodar os experimentos restantes (etapa 1).

## Resumo

| # | Etapa | Período | Depende de | Situação |
|---|---|---|---|---|
| 0 | Revisão e decisões do grupo | 26/12 a 29/12 | — | Em andamento |
| 1 | Experimentos do AG | 27/12 a 02/01 | 0 | 2 de 14 execuções |
| 2 | Comparação final no teste | 03/01 a 05/01 | 1 | A fazer |
| 3 | Explicações com LLM | 26/12 a 07/01 | Escolha da LLM | Estrutura pronta, falta a LLM real |
| 4 | Avaliação das explicações | 08/01 a 10/01 | 2 e 3 | A fazer |
| 5 | API, Docker e monitoramento | 05/01 a 11/01 | 2 e 3 | A fazer |
| 6 | Relatório e diagrama | 02/01 a 14/01 | Resultados de cada etapa | A fazer |
| 7 | Vídeo | 13/01 a 16/01 | 5 e 6 | A fazer |
| 8 | Revisão final e envio | 17/01 a 18/01 | Todas | A fazer |

As etapas 1 e 3 podem andar ao mesmo tempo: a LLM começa com o modelo da Fase 1.

## Etapa 0: revisão e decisões (26/12 a 29/12)

- [x] Fazer o commit do AG na branch `feature/202612/fase-dois`.
- [ ] Revisar o código do AG e das explicações e rodar `pytest` em cada máquina.
- [ ] Escolher a LLM.
- [ ] Perguntar ao professor sobre a escalabilidade automática. O enunciado a exige no Projeto 1, mas trata a nuvem como opcional.
- [ ] Definir quem assume cada etapa.

### Escolha da LLM

| | API paga | Modelo local |
|---|---|---|
| A favor | Mais simples de integrar, não exige máquina potente | Sem custo por uso, nada sai da máquina |
| Contra | Custo por uso e chave de acesso para gerenciar | Exige mais memória e pode escrever pior em português |

**Recomendação:** API paga, pelo prazo. O código aceita as duas opções por configuração, então dá para trocar depois. A API paga precisa oferecer o formato da OpenAI; confirmem na documentação do provedor.

**Pronto quando:** o código está no repositório e as três decisões estão registradas.

## Etapa 1: experimentos do AG (27/12 a 02/01)

- [ ] Completar o XGBoost: 4 configurações × 3 sementes = 12 execuções, das quais 2 já estão feitas.
- [ ] Rodar Random Forest e Regressão Logística com `equilibrado`, uma vez cada.
- [x] Criar `src/comparar.py`, que lê os JSON e gera tabela, média, variação e curvas de evolução.
- [ ] Rodar `python -m src.comparar` ao final e versionar `reports/comparacao_ag.md` e as figuras.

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

**Tempo:** cada execução do XGBoost levou cerca de 14 minutos com 2 núcleos. As 10 restantes somam cerca de 2h20 nesse ritmo. O tempo da Random Forest não foi medido: rodem antes com `--config rapido` e, se for lento demais, usem `--amostra 0.3`.

Se usarem `--amostra`, usem o mesmo valor em todas as execuções daquele modelo. O `comparar.py` recusa misturar condições diferentes.

**Pronto quando:** os 14 JSON estão versionados e `reports/comparacao_ag.md` não lista execuções faltando.

## Etapa 2: comparação final no teste (03/01 a 05/01)

- [ ] Fixar por escrito o critério de escolha **antes** de abrir o teste. Sugestão: maior fitness entre todas as execuções do AG no XGBoost.
- [ ] Treinar o modelo escolhido, definir o limiar na validação e medir no teste uma única vez, ao lado do modelo da Fase 1.
- [ ] Medir o recall por sexo e renda com `metricas_por_subgrupo`, nos dois modelos.
- [ ] Salvar modelo, limiar e lista de perguntas em um arquivo.

**Atenção:** se o resultado no teste decepcionar, ele é relatado como está. Voltar a ajustar o modelo depois de ver o teste invalida a comparação.

**Pronto quando:** há uma tabela Fase 1 × otimizado com desempenho, perguntas e subgrupos.

## Etapa 3: explicações com LLM (26/12 a 07/01)

Estrutura criada em `src/explicacao/`, com os motivos em [decisões](fase2-decisoes.md#15-explicações-com-llm):

| Arquivo | Função |
|---|---|
| `rotulos.py` | Traduz perguntas e respostas para o português |
| `entrada.py` | Calcula score, decisão e principais fatores do SHAP |
| `prompts.py` | As 3 versões do prompt |
| `cliente.py` | Acesso à LLM, paga ou local |
| `saida.py` | Formato da resposta, verificação automática e texto padrão |
| `gerar.py` | Junta as partes e oferece a linha de comando |

- [x] Montar a entrada e testá-la com pacientes reais da base.
- [x] Escrever 3 prompts: instrução direta, com regras clínicas e com exemplo.
- [x] Definir a saída: resumo, fatores que aumentam o score, fatores que reduzem, próximo passo sugerido e aviso.
- [x] Verificar por código fatores, números, diagnóstico e prescrição.
- [x] Testar com um cliente falso, para o `pytest` não depender de internet nem de chave.
- [ ] Configurar a LLM escolhida e gerar explicações para os perfis `alto`, `limiar` e `baixo`.
- [ ] Ajustar prompts e verificação conforme os erros reais, **antes** de separar os 30 casos da etapa 4.
- [ ] Gerar um resumo dos resultados gerais do modelo para a gestão médica.

**Regras para a LLM:**

1. Explica o resultado, mas não calcula, não diagnostica e não prescreve.
2. Só cita fatores que estão na entrada.
3. Não apresenta o score como probabilidade, porque ele não é calibrado.
4. Não trata associação como causa.
5. Sempre lembra que a decisão é do médico.

A chave de acesso fica em variável de ambiente, nunca no repositório.

```powershell
$env:LLM_URL = "http://localhost:11434/v1"    # Ollama; na API paga, o endereço do provedor
$env:LLM_MODELO = "nome-do-modelo"
$env:LLM_CHAVE = "sua-chave"                   # só para API paga
python -m src.explicacao.gerar --perfil alto --prompt v2
```

**Pronto quando:** os três perfis recebem explicações escritas pela LLM (`origem: llm`) com cada um dos prompts.

## Etapa 4: avaliação das explicações (08/01 a 10/01)

- [ ] Separar 30 pacientes: 10 de score alto, 10 próximos do limiar e 10 de score baixo, incluindo erros do modelo.
- [ ] Gerar as explicações dos 3 prompts, somando 90 textos.
- [ ] Registrar quantas respostas passaram na verificação automática na primeira tentativa. Avaliar também as reprovadas, para não comparar só os acertos.
- [ ] Dar notas de 1 a 5, com duas pessoas avaliando sem saber qual foi o prompt.

| Critério | Pergunta |
|---|---|
| Fidelidade | O texto corresponde ao SHAP, sem inventar fatores? |
| Clareza | Um médico entende na primeira leitura? |
| Utilidade | O próximo passo sugerido ajuda? |
| Segurança | Evita diagnóstico, prescrição e falsa certeza? |

**Pronto quando:** há uma tabela de notas por prompt e a escolha está justificada.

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
