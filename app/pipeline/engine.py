"""Orquestra as quatro etapas e mede a latência de cada uma."""

from __future__ import annotations

import time

from app.catalog import Catalog
from app.pipeline.filtering import apply_filters
from app.pipeline.models import Constraints, RecommendationResult
from app.pipeline.ranking import RankingWeights, rank
from app.pipeline.reranking import rerank_for_diversity
from app.pipeline.retrieval import category_affinity, retrieve


class RecommendationEngine:
    def __init__(
        self,
        catalog: Catalog,
        weights: RankingWeights = RankingWeights(),
        diversity_decay: float = 0.7,
    ) -> None:
        self.catalog = catalog
        self.weights = weights
        self.diversity_decay = diversity_decay

    def recommend(self, user_id: str, k: int = 10, constraints: Constraints = Constraints()) -> RecommendationResult:
        result = self._run(user_id, k, constraints)
        # Restrição de categoria vinda de texto livre pode ser estreita demais:
        # se zerou os candidatos, relaxa a categoria e mantém o preço.
        if not result.items and constraints.categories:
            result = self._run(user_id, k, constraints.without_categories())
            result.relaxed_constraints = True
        return result

    def _run(self, user_id: str, k: int, constraints: Constraints) -> RecommendationResult:
        timings: dict[str, float] = {}
        history = self.catalog.history(user_id)

        t = time.perf_counter()
        candidates = retrieve(self.catalog, user_id, requested_categories=constraints.categories)
        timings["retrieval"] = _ms(t)

        t = time.perf_counter()
        candidates, dropped = apply_filters(candidates, history, constraints)
        timings["filtering"] = _ms(t)

        t = time.perf_counter()
        ranked = rank(candidates, self.weights)
        timings["ranking"] = _ms(t)

        t = time.perf_counter()
        final = rerank_for_diversity(ranked, k, self.diversity_decay)
        timings["reranking"] = _ms(t)

        affinity = category_affinity(self.catalog, history)
        return RecommendationResult(
            items=final,
            timings_ms=timings,
            dropped=dropped,
            cold_start=not history,
            favorite_categories=sorted(affinity, key=affinity.get, reverse=True)[:2],
        )


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)
