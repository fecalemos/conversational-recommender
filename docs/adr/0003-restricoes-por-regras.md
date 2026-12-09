# ADR 0003 — Restrições de preço e categoria extraídas por regras, não pelo LLM

- **Status:** aceito
- **Data:** 2026-12

## Contexto

Pedidos como "até R$ 300" ou "algo para cozinhar" precisam virar filtros **antes** de o pipeline montar os candidatos. Se o filtro só acontecer depois, o top-K enviado ao LLM pode não ter nenhum item adequado.

## Opções consideradas

1. **Duas chamadas ao LLM:** uma extrai a intenção em JSON, a outra escolhe os produtos. Cobre mais variações de linguagem, mas dobra a latência e o custo de toda requisição.
2. **Uma chamada só, e o LLM filtra os candidatos.** Barato, mas o filtro de preço vira uma "instrução" que o modelo pode ignorar, e os candidatos podem não incluir nada da categoria pedida.
3. **Regras determinísticas** (regex de preço e dicionário de palavras por categoria) antes do pipeline.

## Decisão

Opção 3. As regras são baratas (microssegundos), testáveis e garantem o teto de preço no próprio filtro do pipeline. A categoria pedida também vira fonte de retrieval (`requested_category`), para pedidos fora do histórico do cliente, como presentes.

Se a categoria inferida esvaziar o resultado, o motor relaxa a categoria e mantém o preço (`constraints.relaxed = true`).

## Consequências

- O teto de preço é garantido por código: o script de avaliação mede `price_violations` e o valor esperado é 0.
- Uma única chamada ao LLM por requisição.
- **Custo aceito:** frases sem as palavras-chave ("algo para quem acabou de se mudar") não ativam o filtro de categoria. Nesses casos, quem interpreta a intenção é o LLM, mas só dentro dos candidatos recebidos. Se a avaliação mostrar muitas perdas desse tipo, a evolução natural é a opção 1 com cache da extração, ou embeddings no retrieval.
