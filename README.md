# Conversational Recommender

[![CI](https://github.com/fecalemos/conversational-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/fecalemos/conversational-recommender/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Serviço em Python que junta um **pipeline clássico de recomendação** (retrieval → filtros → ranking → reranking) a um **LLM** para atender pedidos em linguagem natural, como *"quero um presente para quem gosta de cozinhar, até R$ 300"*.

O LLM **não inventa produtos**: ele só escolhe e explica itens que o pipeline já recuperou, filtrou e ranqueou. Se o modelo falhar, demorar ou responder algo inválido, o serviço responde mesmo assim com o ranking do pipeline.

> Inspirado na arquitetura de uma plataforma de recomendação que construí em produção (mais de 1 milhão de recomendações por dia, latência abaixo de 100 ms). Este repositório é uma **reimplementação do zero**, com catálogo e histórico **sintéticos**, sem nenhum código ou dado proprietário.

## Por que esse desenho

| Abordagem | Problema |
|---|---|
| Só pipeline | Não entende "presente para minha mãe que adora café". |
| Só LLM com o catálogo no prompt | Caro, lento, não escala para milhares de itens e **alucina** produtos e preços. |
| **Pipeline + LLM com grounding** | O pipeline garante relevância, estoque e preço; o LLM interpreta o pedido e explica a escolha. |

## Arquitetura

```mermaid
flowchart LR
    U[Cliente] -->|mensagem| API[FastAPI /chat]
    API --> C[Extração de restrições<br/>preço e categoria, por regras]
    C --> P

    subgraph P[Pipeline de recomendação]
        R[Retrieval<br/>co-compra, afinidade,<br/>popular, categoria pedida] --> F[Filtros<br/>já comprado, estoque,<br/>preço, categoria]
        F --> RK[Ranking<br/>sinais ponderados]
        RK --> RR[Reranking<br/>diversidade]
    end

    P -->|top-K candidatos| CA{Cache}
    CA -->|hit| OUT
    CA -->|miss| LLM[LLM<br/>escolhe até 3 e explica]
    LLM --> G[Guardrails<br/>JSON válido, IDs só<br/>da lista de candidatos]
    G -->|ok| OUT[Resposta]
    LLM -.->|timeout / erro| FB[Fallback<br/>top do pipeline]
    G -.->|inválido| FB
    FB --> OUT
```

Cada requisição registra latência por etapa, tokens consumidos e custo estimado, expostos em `/metrics` e em log JSON.

## Decisões de arquitetura (trade-offs)

| Decisão | Ganho | Custo aceito | ADR |
|---|---|---|---|
| LLM só escolhe entre candidatos do pipeline | Zero produto inventado chega ao cliente; prompt pequeno e barato | O LLM não "descobre" itens fora do top-K | [0001](docs/adr/0001-grounding-no-pipeline.md) |
| Fallback determinístico em vez de retries | Latência previsível; o serviço nunca fica sem resposta | Resposta menos personalizada quando o LLM falha | [0002](docs/adr/0002-fallback-deterministico.md) |
| Restrições (preço, categoria) por regras, não pelo LLM | Filtro aplicado **antes** do LLM, sem custo extra nem segunda chamada | Cobre menos variações de linguagem | [0003](docs/adr/0003-restricoes-por-regras.md) |

## Como rodar

```bash
git clone https://github.com/fecalemos/conversational-recommender.git
cd conversational-recommender
python -m venv .venv && source .venv/bin/activate
make install
make run          # http://localhost:8000/docs
```

**Sem chave de API** o serviço sobe com um provedor `fake` determinístico, útil para testar o fluxo inteiro offline. Para usar o Claude:

```bash
cp .env.example .env   # preencha ANTHROPIC_API_KEY e os preços por milhão de tokens
export $(grep -v '^#' .env | xargs)
make run
```

Com Docker: `make docker`.

### Exemplos

```bash
# Pipeline puro
curl "localhost:8000/users/u001/recommendations?k=5"

# Conversa
curl -X POST localhost:8000/chat \
  -H "content-type: application/json" \
  -d '{"user_id": "u001", "message": "Quero um presente de cozinha até R$ 300"}'
```

Resposta (ilustrativa, resumida):

```json
{
  "reply": "Separei opções de cozinha dentro do seu orçamento...",
  "items": [
    {"product_id": "P0024", "name": "Jogo de Facas Atlas Eco", "price": 245.93, "reason": "..."}
  ],
  "used_fallback": false,
  "llm": {"model": "...", "input_tokens": 950, "output_tokens": 140, "estimated_cost_usd": 0.0012},
  "constraints": {"max_price": 300.0, "categories": ["cozinha"], "relaxed": false},
  "timings_ms": {"pipeline_retrieval": 0.4, "pipeline_ranking": 0.03, "llm": 812.5, "total": 814.1}
}
```

## Avaliação

`make eval` roda um conjunto fixo de pedidos (incluindo um item fora do catálogo e uma tentativa de *prompt injection*) e mede:

- taxa de fallback, por motivo;
- **IDs inventados** pelo modelo e descartados pelo guardrail;
- itens acima do teto de preço pedido (precisa ser 0);
- latência p50/p95, tokens e custo estimado.

```bash
make eval                                   # offline, provedor fake
LLM_PROVIDER=anthropic make eval            # modelo real
```

## Testes

```bash
make test   # 34 testes: pipeline, guardrails, fallback, cache, provedor, API
make lint
```

Os testes cobrem, entre outros: nunca recomendar item já comprado ou sem estoque, cold start, respeito ao teto de preço, diversidade no reranking, descarte de IDs inventados, JSON inválido, timeout do LLM, tentativa de injeção via tags e cache.

## Estrutura

```
app/
  catalog.py            catálogo e histórico sintéticos (seed fixa)
  pipeline/
    retrieval.py        fontes de candidatos
    filtering.py        regras de negócio com contagem de descartes
    ranking.py          score ponderado (ponto de troca por um modelo aprendido)
    reranking.py        diversidade por categoria
    engine.py           orquestração e latência por etapa
  llm/
    providers.py        Anthropic + fake, atrás de um protocolo comum
    prompt.py           prompt, sanitização e validação da resposta
    concierge.py        fluxo completo: restrições, cache, LLM, guardrails, fallback
  observability.py      métricas, cache TTL, log JSON
  api.py                FastAPI
scripts/evaluate.py     avaliação offline
docs/adr/               decisões de arquitetura
```

## Limitações e próximos passos

- **Dados sintéticos.** As métricas de relevância não refletem um catálogo real.
- **Ranking linear.** Em produção, entraria um modelo de *learning to rank* no lugar de `ranking.py`, sem mudar o contrato das outras etapas.
- **Cache e métricas em memória.** Num ambiente com várias réplicas: Redis para o cache e OpenTelemetry/Prometheus para métricas e traces.
- **Busca semântica.** Próximo passo natural: embeddings dos produtos (ex.: pgvector) como mais uma fonte de retrieval, para entender pedidos sem palavra-chave de categoria.
- **Streaming** da resposta do LLM para reduzir a latência percebida na conversa.

## Licença

MIT
