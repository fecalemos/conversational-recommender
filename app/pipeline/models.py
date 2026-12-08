from __future__ import annotations

from dataclasses import dataclass, field

from app.catalog import Product


@dataclass(frozen=True)
class Constraints:
    """Restrições explícitas do pedido (ex.: extraídas da mensagem do cliente)."""

    max_price: float | None = None
    categories: frozenset[str] | None = None

    def without_categories(self) -> Constraints:
        return Constraints(max_price=self.max_price, categories=None)


@dataclass
class Candidate:
    product: Product
    sources: set[str] = field(default_factory=set)
    features: dict[str, float] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class RecommendationResult:
    items: list[Candidate]
    timings_ms: dict[str, float]
    dropped: dict[str, int]
    cold_start: bool
    favorite_categories: list[str]
    relaxed_constraints: bool = False
