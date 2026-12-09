# ADR 0002 — Fallback determinístico em vez de retries agressivos

- **Status:** aceito
- **Data:** 2026-12

## Contexto

A chamada ao LLM é a etapa mais lenta e menos previsível da requisição: pode demorar, sofrer rate limit, cair por rede ou devolver um formato inválido. Numa jornada conversacional, o cliente percebe a espera diretamente.

## Opções consideradas

1. **Retries com backoff** até obter uma resposta válida. Aumenta a chance de resposta "inteligente", mas a latência de cauda (p95/p99) explode e o custo cresce a cada nova tentativa.
2. **Propagar o erro** para o cliente. Simples, mas a experiência quebra.
3. **Timeout curto, no máximo 1 retry do SDK, e fallback para o ranking do pipeline.**

## Decisão

Opção 3. Timeout configurável (`LLM_TIMEOUT_S`, padrão 8 s) e `max_retries=1`. Em qualquer falha, seja exceção, JSON inválido ou resposta só com IDs inventados, o serviço monta a resposta com os 3 primeiros itens do pipeline e explicações derivadas dos sinais de retrieval ("comprado junto com itens do histórico", "categoria favorita").

A resposta informa `used_fallback` e `fallback_reason`, e a métrica `fallback_reason:*` permite alertar quando a taxa sobe.

## Consequências

- O serviço sempre responde, com latência máxima limitada.
- A degradação é visível em métricas, não silenciosa.
- **Custo aceito:** quando o LLM falha, a resposta é menos personalizada ao texto do pedido. As restrições extraídas por regras (preço e categoria; ver ADR 0003) continuam aplicadas no fallback.
