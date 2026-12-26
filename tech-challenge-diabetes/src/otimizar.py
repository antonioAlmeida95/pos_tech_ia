"""Executa um experimento de otimização e compara com o modelo da Fase 1.

Uso (a partir desta pasta do projeto):
    python -m src.otimizar --modelo xgboost --config equilibrado
    python -m src.otimizar --config aleatoria          # referência, mesmo orçamento
    python -m src.otimizar --config rapido             # teste de poucos minutos

O conjunto de teste não é usado aqui: ele fica reservado para a comparação final.
"""
import argparse
import json
import logging
from dataclasses import asdict, replace

from sklearn.model_selection import train_test_split

from src.config import FEATURES, PASTA_RESULTADOS, RANDOM_STATE, RECALL_ALVO
from src.evaluate import metricas, pontos_de_operacao
from src.genetico.algoritmo import ConfigAG, executar_ag, executar_busca_aleatoria
from src.genetico.fitness import PENALIDADE_PADRAO, AvaliadorCV
from src.genetico.modelos import MODELOS, construir_modelo, criar_espaco, parametros_fase1
from src.logs import configurar_logs
from src.preprocessing import carregar_dados, preparar_dados, separar_conjuntos

# Nome fixo: com `python -m`, __name__ seria "__main__" e ficaria fora do logger do projeto
logger = logging.getLogger("src.otimizar")

PASTA_EXPERIMENTOS = PASTA_RESULTADOS / "experimentos"
PASTA_LOGS = PASTA_RESULTADOS / "logs"

# Os três experimentos têm o mesmo orçamento e mudam o equilíbrio entre explorar
# soluções novas e refinar as boas
CONFIGURACOES = {
    "refinamento": ConfigAG("refinamento", populacao=10, taxa_mutacao=0.05, taxa_cruzamento=0.9),
    "equilibrado": ConfigAG("equilibrado", populacao=20, taxa_mutacao=0.15, taxa_cruzamento=0.9),
    "exploracao": ConfigAG("exploracao", populacao=40, taxa_mutacao=0.30, taxa_cruzamento=0.7),
    "rapido": ConfigAG("rapido", populacao=8, avaliacoes=20),
}
ALEATORIA = "aleatoria"


def avaliar_na_validacao(modelo, parametros, features, dados) -> dict:
    """Treina no treino completo e mede na validação, no limiar de recall-alvo."""
    X_train, X_val, y_train, y_val = dados
    ajustado = construir_modelo(modelo, parametros, features)
    ajustado.fit(X_train[features], y_train)
    proba = ajustado.predict_proba(X_val[features])[:, 1]
    pontos = pontos_de_operacao(y_val, proba).set_index("criterio")
    ponto = pontos.loc[f"Recall >= {RECALL_ALVO:.0%}"]
    return {**metricas(y_val, proba, ponto["limiar"]), "limiar": ponto["limiar"],
            "alarmes_falsos_por_1000": ponto["alarmes_falsos_por_1000"]}


def otimizar(modelo: str, config: str, avaliacoes: int | None = None, semente: int = RANDOM_STATE,
             penalidade: float = PENALIDADE_PADRAO, amostra: float = 1.0) -> dict:
    """Roda a busca e devolve o experimento completo, pronto para salvar."""
    X_train, X_val, _, y_train, y_val, _ = separar_conjuntos(preparar_dados(carregar_dados()))
    peso_balanceado = float((y_train == 0).sum() / (y_train == 1).sum())

    X_busca, y_busca = X_train, y_train
    if amostra < 1:
        X_busca, _, y_busca, _ = train_test_split(X_train, y_train, train_size=amostra,
                                                  stratify=y_train, random_state=RANDOM_STATE)
    espaco = criar_espaco(modelo)
    avaliador = AvaliadorCV(modelo, X_busca, y_busca, penalidade)

    referencia = parametros_fase1(modelo, peso_balanceado)
    fitness_ref, detalhes_ref = avaliador(referencia)
    logger.info("Referência da Fase 1", extra={"dados": {"fitness": fitness_ref, **detalhes_ref}})

    if config == ALEATORIA:
        orcamento = avaliacoes or ConfigAG(ALEATORIA).avaliacoes
        descricao = {"nome": ALEATORIA, "avaliacoes": orcamento, "semente": semente}
        resultado = executar_busca_aleatoria(espaco, avaliador, orcamento, semente)
    else:
        config_ag = replace(CONFIGURACOES[config], semente=semente)
        if avaliacoes:
            config_ag = replace(config_ag, avaliacoes=avaliacoes)
        descricao = asdict(config_ag)
        resultado = executar_ag(espaco, avaliador, config_ag)

    parametros, features = espaco.decodificar(resultado.melhor)
    features = features or list(FEATURES)
    dados = (X_train, X_val, y_train, y_val)
    return {
        "modelo": modelo,
        "config": descricao,
        "penalidade": penalidade,
        "amostra": amostra,
        "segundos": round(resultado.segundos, 1),
        "referencia_fase1": {
            "parametros": referencia, "fitness": fitness_ref, **detalhes_ref,
            "validacao": avaliar_na_validacao(modelo, referencia, list(FEATURES), dados)},
        "melhor": {
            "parametros": parametros, "features": features, "fitness": resultado.melhor.fitness,
            **resultado.melhor.detalhes,
            "validacao": avaliar_na_validacao(modelo, parametros, features, dados)},
        "historico": resultado.historico,
    }


def main(argumentos: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Otimização de hiperparâmetros por algoritmo genético")
    parser.add_argument("--modelo", choices=MODELOS, default="xgboost")
    parser.add_argument("--config", choices=[*CONFIGURACOES, ALEATORIA], default="equilibrado")
    parser.add_argument("--avaliacoes", type=int, help="orçamento de avaliações (padrão: o da configuração)")
    parser.add_argument("--semente", type=int, default=RANDOM_STATE)
    parser.add_argument("--penalidade", type=float, default=PENALIDADE_PADRAO,
                        help="desconto no fitness quando todas as perguntas são usadas")
    parser.add_argument("--amostra", type=float, default=1.0,
                        help="fração do treino usada na busca, entre 0 e 1")
    args = parser.parse_args(argumentos)
    if not 0 < args.amostra <= 1:
        parser.error("--amostra deve estar entre 0 e 1")

    nome = f"{args.modelo}_{args.config}_s{args.semente}"
    configurar_logs(PASTA_LOGS / f"{nome}.jsonl")
    logger.info("Início do experimento", extra={"dados": vars(args)})
    experimento = otimizar(**vars(args))

    PASTA_EXPERIMENTOS.mkdir(parents=True, exist_ok=True)
    destino = PASTA_EXPERIMENTOS / f"{nome}.json"
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(experimento, f, ensure_ascii=False, indent=2, default=float)

    for titulo, chave in (("Fase 1", "referencia_fase1"), ("Otimizado", "melhor")):
        lado = experimento[chave]
        logger.info("%s na validação", titulo, extra={"dados": {
            "perguntas": lado["n_perguntas"],
            **{m: float(lado["validacao"][m]) for m in
               ("pr_auc", "roc_auc", "recall", "precisao", "alarmes_falsos_por_1000")}}})
    logger.info("Experimento salvo em %s", destino)


if __name__ == "__main__":
    main()
