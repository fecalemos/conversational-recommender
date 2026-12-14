from app.catalog import Product, generate_catalog
from app.pipeline.engine import RecommendationEngine
from app.pipeline.filtering import apply_filters
from app.pipeline.models import Candidate, Constraints
from app.pipeline.reranking import rerank_for_diversity

CATALOG = generate_catalog()
ENGINE = RecommendationEngine(CATALOG)


def _cand(pid: str, category: str, score: float, price: float = 100.0, in_stock: bool = True) -> Candidate:
    p = Product(pid, pid, category, price, in_stock, 4.5, 0.5)
    return Candidate(product=p, score=score)


def test_catalog_is_deterministic():
    other = generate_catalog()
    assert other.products == CATALOG.products
    assert other.histories == CATALOG.histories


def test_never_recommends_already_purchased_or_out_of_stock():
    for user_id in list(CATALOG.histories)[:20]:
        rec = ENGINE.recommend(user_id, k=10)
        history = set(CATALOG.history(user_id))
        for c in rec.items:
            assert c.product.id not in history
            assert c.product.in_stock


def test_cold_start_falls_back_to_popular_items():
    rec = ENGINE.recommend("usuario-novo", k=5)
    assert rec.cold_start
    assert len(rec.items) == 5
    assert all("popular" in c.sources for c in rec.items)


def test_respects_max_price():
    rec = ENGINE.recommend("u001", k=10, constraints=Constraints(max_price=150))
    assert rec.items
    assert all(c.product.price <= 150 for c in rec.items)


def test_relaxes_category_when_it_empties_the_result():
    rec = ENGINE.recommend("u001", k=5, constraints=Constraints(max_price=1, categories=frozenset({"games"})))
    assert rec.items == []  # preço impossível: nada a relaxar além da categoria
    rec = ENGINE.recommend("u001", k=5, constraints=Constraints(categories=frozenset({"inexistente"})))
    assert rec.items and rec.relaxed_constraints


def test_filters_report_drop_reasons():
    cands = [_cand("A", "casa", 1, in_stock=False), _cand("B", "casa", 1, price=999), _cand("C", "casa", 1)]
    kept, dropped = apply_filters(cands, history=["C"], constraints=Constraints(max_price=500))
    assert kept == []
    assert dropped == {"out_of_stock": 1, "above_max_price": 1, "already_purchased": 1}


def test_reranking_promotes_diversity():
    cands = [_cand("A1", "casa", 1.0), _cand("A2", "casa", 0.95), _cand("A3", "casa", 0.9), _cand("B1", "livros", 0.8)]
    top3 = rerank_for_diversity(cands, k=3, decay=0.7)
    assert [c.product.id for c in top3] == ["A1", "B1", "A2"]


def test_pipeline_is_fast():
    rec = ENGINE.recommend("u010", k=10)
    assert sum(rec.timings_ms.values()) < 50  # ms, sem I/O


def test_requested_category_is_retrieved_even_outside_history():
    history_cats = {CATALOG.products[p].category for p in CATALOG.history("u001")}
    target = next(c for c in CATALOG.categories if c not in history_cats)
    rec = ENGINE.recommend("u001", k=5, constraints=Constraints(categories=frozenset({target})))
    assert len(rec.items) == 5
    assert all(c.product.category == target for c in rec.items)
    assert not rec.relaxed_constraints
