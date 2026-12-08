"""Etapa 3 — ranking.

Combinação linear de sinais normalizados. É deliberadamente simples e
explicável: no lugar dela entraria um modelo aprendido (ex.: LightGBM/LTR)
sem mudar o contrato das outras etapas.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.pipeline.models import Candidate


@dataclass(frozen=True)
class RankingWeights:
    co_purchase: float = 0.45
    affinity: float = 0.30
    popularity: float = 0.15
    rating: float = 0.10


def rank(candidates: list[Candidate], weights: RankingWeights = RankingWeights()) -> list[Candidate]:
    max_co = max((c.features.get("co_purchase", 0.0) for c in candidates), default=0.0) or 1.0
    for c in candidates:
        co = c.features.get("co_purchase", 0.0) / max_co
        c.features["co_purchase_norm"] = round(co, 4)
        c.score = (
            weights.co_purchase * co
            + weights.affinity * c.features.get("affinity", 0.0)
            + weights.popularity * c.product.popularity
            + weights.rating * (c.product.rating / 5.0)
        )
    return sorted(candidates, key=lambda c: (c.score, c.product.id), reverse=True)
