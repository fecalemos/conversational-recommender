"""Etapa 2 — filtros de negócio. Cada descarte é contado por motivo (observabilidade)."""

from __future__ import annotations

from collections import Counter

from app.pipeline.models import Candidate, Constraints


def apply_filters(
    candidates: list[Candidate], history: list[str], constraints: Constraints
) -> tuple[list[Candidate], dict[str, int]]:
    purchased = set(history)
    dropped: Counter = Counter()
    kept: list[Candidate] = []
    for cand in candidates:
        p = cand.product
        if p.id in purchased:
            dropped["already_purchased"] += 1
        elif not p.in_stock:
            dropped["out_of_stock"] += 1
        elif constraints.max_price is not None and p.price > constraints.max_price:
            dropped["above_max_price"] += 1
        elif constraints.categories and p.category not in constraints.categories:
            dropped["category_mismatch"] += 1
        else:
            kept.append(cand)
    return kept, dict(dropped)
