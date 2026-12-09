# ADR 0001 — O LLM só escolhe entre candidatos do pipeline

- **Status:** aceito
- **Data:** 2026-12

## Contexto

O serviço precisa responder pedidos em linguagem natural com produtos reais, em estoque e dentro do preço pedido. LLMs entendem bem a intenção, mas não conhecem o catálogo e inventam produtos, preços e características quando não têm contexto.

## Opções consideradas

1. **LLM livre**, sem contexto do catálogo. Barato de construir, mas alucina e não respeita estoque nem preço.
2. **Catálogo inteiro (ou grande parte) no prompt.** Custo e latência crescem com o catálogo e a qualidade cai com contexto longo.
3. **Pipeline de recomendação gera o top-K e o LLM escolhe e explica dentro dele.**

## Decisão

Opção 3. O pipeline (retrieval, filtros, ranking, reranking) entrega até `CANDIDATES_K` itens já filtrados por estoque, histórico e preço. O LLM recebe só esses itens e precisa devolver os IDs. A resposta passa por validação: qualquer ID fora da lista é descartado e contado na métrica `hallucinated_ids`.

## Consequências

- Nenhum produto inventado chega ao cliente, mesmo que o modelo erre.
- O prompt tem tamanho limitado e previsível (custo por requisição estável).
- Regras de negócio (estoque, já comprado) continuam no código, testáveis, e não dependem do modelo obedecer.
- **Custo aceito:** se o item ideal não estiver no top-K, o LLM não consegue sugeri-lo. A qualidade do retrieval passa a ser o teto da qualidade da conversa. A mitigação prevista é adicionar busca semântica por embeddings como nova fonte de retrieval.
