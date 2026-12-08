from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from app.catalog import generate_catalog
from app.config import Settings
from app.llm.concierge import Concierge
from app.llm.providers import LLMProvider, build_provider
from app.observability import Metrics, setup_logging
from app.pipeline.engine import RecommendationEngine
from app.pipeline.models import Constraints


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64, examples=["u001"])
    message: str = Field(min_length=1, max_length=1000, examples=["Quero um presente de cozinha até R$ 300"])


def create_app(settings: Settings | None = None, provider: LLMProvider | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    catalog = generate_catalog()
    engine = RecommendationEngine(catalog)
    metrics = Metrics()
    concierge = Concierge(engine, provider or build_provider(settings), settings, metrics)

    app = FastAPI(
        title="Conversational Recommender",
        description="Pipeline de recomendação + LLM com grounding, guardrails e fallback.",
        version="0.1.0",
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "llm_provider": concierge.provider.name, "model": settings.llm_model}

    @app.get("/users/{user_id}/recommendations")
    def recommendations(
        user_id: str,
        k: int = Query(10, ge=1, le=50),
        max_price: float | None = Query(None, gt=0),
    ) -> dict:
        rec = engine.recommend(user_id, k=k, constraints=Constraints(max_price=max_price))
        metrics.observe("recommendations_total", sum(rec.timings_ms.values()))
        return {
            "user_id": user_id,
            "cold_start": rec.cold_start,
            "items": [
                {
                    "product_id": c.product.id,
                    "name": c.product.name,
                    "category": c.product.category,
                    "price": c.product.price,
                    "score": round(c.score, 4),
                    "sources": sorted(c.sources),
                }
                for c in rec.items
            ],
            "dropped": rec.dropped,
            "timings_ms": rec.timings_ms,
        }

    @app.post("/chat")
    def chat(req: ChatRequest) -> dict:
        if not req.message.strip():
            raise HTTPException(status_code=422, detail="mensagem vazia")
        return asdict(concierge.chat(req.user_id, req.message))

    @app.get("/metrics")
    def get_metrics() -> dict:
        return metrics.snapshot()

    return app


setup_logging()
app = create_app()
