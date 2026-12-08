"""Etapa 1 — recuperação de candidatos a partir de várias fontes.

Fontes:
- co_purchase: itens comprados junto com o histórico do usuário (item-to-item);
- category_affinity: mais vendidos nas categorias favoritas do usuário;
- popular: mais vendidos da loja (garante resultado no cold start);
- requested_category: mais vendidos da categoria pedida na mensagem, mesmo
  que ela não apareça no histórico (ex.: presente para outra pessoa).
"""

from __future__ import annotations

from collections import Counter

from app.catalog import Catalog
from app.pipeline.models import Candidate


def category_affinity(catalog: Catalog, history: list[str]) -> dict[str, float]:
    """Participação de cada categoria no histórico (0..1)."""
    if not history:
        return {}
    counts = Counter(catalog.products[pid].category for pid in history if pid in catalog.products)
    total = sum(counts.values())
    return {cat: n / total for cat, n in counts.items()}


def retrieve(
    catalog: Catalog, user_id: str, per_source: int = 40, requested_categories: frozenset[str] | None = None
) -> list[Candidate]:
    history = catalog.history(user_id)
    affinity = category_affinity(catalog, history)
    candidates: dict[str, Candidate] = {}

    def add(pid: str, source: str) -> Candidate:
        cand = candidates.get(pid)
        if cand is None:
            product = catalog.products[pid]
            cand = Candidate(
                product=product,
                features={"co_purchase": 0.0, "affinity": affinity.get(product.category, 0.0)},
            )
            candidates[pid] = cand
        cand.sources.add(source)
        return cand

    co_scores: Counter = Counter()
    for pid in history:
        co_scores.update(catalog.co_purchase.get(pid, {}))
    for pid, score in co_scores.most_common(per_source):
        add(pid, "co_purchase").features["co_purchase"] = float(score)

    top_categories = sorted(affinity, key=affinity.get, reverse=True)[:2]
    for cat in top_categories:
        for product in catalog.top_in_category(cat, per_source // 2):
            add(product.id, "category_affinity")

    for product in catalog.top_popular(per_source // 2):
        add(product.id, "popular")

    for cat in sorted(requested_categories or []):
        for product in catalog.top_in_category(cat, per_source // 2):
            add(product.id, "requested_category")

    return list(candidates.values())
