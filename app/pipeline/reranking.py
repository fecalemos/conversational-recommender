"""Etapa 4 — reranking por diversidade.

Seleção gulosa: a cada item já escolhido de uma categoria, o score dos
demais itens dessa categoria é multiplicado por `decay`. Evita uma vitrine
com 10 itens iguais sem perder muito da relevância do ranking.
"""

from __future__ import annotations

from collections import Counter

from app.pipeline.models import Candidate


def rerank_for_diversity(candidates: list[Candidate], k: int, decay: float = 0.7) -> list[Candidate]:
    remaining = list(candidates)
    selected: list[Candidate] = []
    per_category: Counter = Counter()
    while remaining and len(selected) < k:
        best = max(
            remaining,
            key=lambda c: (c.score * decay ** per_category[c.product.category], c.product.id),
        )
        remaining.remove(best)
        selected.append(best)
        per_category[best.product.category] += 1
    return selected
