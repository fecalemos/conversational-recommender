"""Concierge: une o pipeline de recomendação ao LLM.

Fluxo:
1. Extrai restrições determinísticas da mensagem (preço, categoria) — sem LLM.
2. Roda o pipeline (retrieval → filtros → ranking → reranking) e pega top-K.
3. Envia ao LLM apenas esses candidatos como contexto (grounding).
4. Valida a resposta: IDs fora da lista são descartados.
5. Qualquer falha (timeout, erro, JSON inválido, nada aproveitável) cai no
   fallback: resposta montada direto do ranking do pipeline.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field, replace

from app.config import Settings
from app.llm.prompt import (
    SOURCE_LABELS,
    InvalidLLMOutput,
    build_system_prompt,
    build_user_prompt,
    parse_llm_output,
)
from app.llm.providers import LLMProvider
from app.observability import Metrics, TTLCache
from app.pipeline.engine import RecommendationEngine
from app.pipeline.models import Candidate, Constraints

log = logging.getLogger("concierge")

CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "cozinha": ["cozinha", "cozinhar", "chef", "receita", "cafe"],
    "eletronicos": ["eletronico", "fone", "tecnologia", "gadget", "celular", "computador"],
    "casa": ["casa", "decoracao", "quarto", "sala", "apartamento"],
    "esporte": ["esporte", "corrida", "academia", "treino", "yoga", "trilha", "bike"],
    "livros": ["livro", "leitura", "ler"],
    "beleza": ["beleza", "skincare", "cabelo", "perfume", "maquiagem"],
    "games": ["game", "jogo", "videogame", "console", "gamer"],
}

PRICE_PATTERN = re.compile(
    r"(?:ate|no maximo|menos de|abaixo de|max\.?)\s*(?:r\$)?\s*(\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:[.,]\d+)?)"
)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def extract_constraints(message: str) -> Constraints:
    """Regras simples e baratas para o que não precisa de LLM."""
    text = _normalize(message)
    max_price = None
    if m := PRICE_PATTERN.search(text):
        raw = m.group(1)
        if "," in raw:
            raw = raw.replace(".", "").replace(",", ".")
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw):
            raw = raw.replace(".", "")
        max_price = float(raw)
    words = set(re.findall(r"[a-z]+", text))
    cats = {
        cat for cat, keywords in CATEGORY_KEYWORDS.items() if any(k in words or (k + "s") in words for k in keywords)
    }
    return Constraints(max_price=max_price, categories=frozenset(cats) or None)


@dataclass
class ChatItem:
    product_id: str
    name: str
    category: str
    price: float
    reason: str


@dataclass
class ChatResult:
    reply: str
    items: list[ChatItem]
    used_fallback: bool
    fallback_reason: str | None = None
    cached: bool = False
    llm: dict | None = None
    constraints: dict = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)


class Concierge:
    def __init__(
        self,
        engine: RecommendationEngine,
        provider: LLMProvider,
        settings: Settings,
        metrics: Metrics | None = None,
        cache: TTLCache | None = None,
    ) -> None:
        self.engine = engine
        self.provider = provider
        self.settings = settings
        self.metrics = metrics or Metrics()
        self.cache = cache or TTLCache(settings.cache_ttl_s, settings.cache_max_entries)
        self.system_prompt = build_system_prompt(settings.max_items_in_reply)

    def chat(self, user_id: str, message: str) -> ChatResult:
        start = time.perf_counter()
        self.metrics.incr("chat_requests")
        constraints = extract_constraints(message)

        rec = self.engine.recommend(user_id, k=self.settings.candidates_k, constraints=constraints)
        timings = {f"pipeline_{k}": v for k, v in rec.timings_ms.items()}
        constraints_info = {
            "max_price": constraints.max_price,
            "categories": sorted(constraints.categories or []),
            "relaxed": rec.relaxed_constraints,
        }

        if not rec.items:
            return self._finish(
                ChatResult(
                    reply="Não encontrei produtos que atendam a esse pedido. Quer ajustar o valor ou a categoria?",
                    items=[],
                    used_fallback=True,
                    fallback_reason="no_candidates",
                    constraints=constraints_info,
                    timings_ms=timings,
                ),
                start,
                user_id,
            )

        candidates = {c.product.id: c for c in rec.items}
        cache_key = self._cache_key(user_id, message, list(candidates))
        if (cached := self.cache.get(cache_key)) is not None:
            self.metrics.incr("cache_hits")
            return self._finish(replace(cached, cached=True, timings_ms=timings), start, user_id)

        user_prompt = build_user_prompt(message, rec.items, rec.favorite_categories)
        t = time.perf_counter()
        try:
            response = self.provider.complete(self.system_prompt, user_prompt)
        except Exception as exc:  # timeout, rate limit, rede, chave inválida...
            timings["llm"] = _ms(t)
            log.warning("llm_error", extra={"fields": {"error": type(exc).__name__}})
            return self._finish(
                self._fallback(rec.items, f"llm_error:{type(exc).__name__}", constraints_info, timings),
                start,
                user_id,
            )
        timings["llm"] = _ms(t)
        llm_info = self._llm_usage(response)

        try:
            parsed = parse_llm_output(response.text, set(candidates), self.settings.max_items_in_reply)
        except InvalidLLMOutput as exc:
            log.warning("llm_invalid_output", extra={"fields": {"error": str(exc)}})
            result = self._fallback(rec.items, "invalid_output", constraints_info, timings)
            result.llm = llm_info
            return self._finish(result, start, user_id)

        if parsed.hallucinated_ids:
            self.metrics.incr("hallucinated_ids", len(parsed.hallucinated_ids))
            log.warning("llm_hallucinated_ids", extra={"fields": {"ids": parsed.hallucinated_ids}})

        if not parsed.items and parsed.hallucinated_ids:
            # O modelo tentou recomendar, mas nada era válido: não confiar no texto.
            result = self._fallback(rec.items, "only_hallucinated_ids", constraints_info, timings)
            result.llm = llm_info
            return self._finish(result, start, user_id)

        result = ChatResult(
            reply=parsed.reply,
            items=[self._item(candidates[pid], reason) for pid, reason in parsed.items],
            used_fallback=False,
            llm=llm_info,
            constraints=constraints_info,
            timings_ms=timings,
        )
        self.cache.set(cache_key, result)
        return self._finish(result, start, user_id)

    # ---------------------------------------------------------------- helpers

    def _fallback(self, ranked: list[Candidate], reason: str, constraints: dict, timings: dict) -> ChatResult:
        self.metrics.incr("fallbacks")
        self.metrics.incr(f"fallback_reason:{reason.split(':')[0]}")
        top = ranked[: self.settings.max_items_in_reply]
        items = [self._item(c, "; ".join(sorted(SOURCE_LABELS[s] for s in c.sources)).capitalize()) for c in top]
        return ChatResult(
            reply="Separei estas opções com base no seu histórico e no que está em alta na loja.",
            items=items,
            used_fallback=True,
            fallback_reason=reason,
            constraints=constraints,
            timings_ms=timings,
        )

    def _llm_usage(self, response) -> dict:
        cost = (
            response.input_tokens * self.settings.price_input_per_mtok
            + response.output_tokens * self.settings.price_output_per_mtok
        ) / 1_000_000
        self.metrics.incr("llm_input_tokens", response.input_tokens)
        self.metrics.incr("llm_output_tokens", response.output_tokens)
        self.metrics.incr("llm_cost_usd", cost)
        return {
            "provider": self.provider.name,
            "model": response.model,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "estimated_cost_usd": round(cost, 6),
        }

    @staticmethod
    def _item(c: Candidate, reason: str) -> ChatItem:
        p = c.product
        return ChatItem(product_id=p.id, name=p.name, category=p.category, price=p.price, reason=reason)

    @staticmethod
    def _cache_key(user_id: str, message: str, candidate_ids: list[str]) -> str:
        raw = "|".join([user_id, _normalize(" ".join(message.split())), ",".join(candidate_ids)])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _finish(self, result: ChatResult, start: float, user_id: str) -> ChatResult:
        result.timings_ms["total"] = _ms(start)
        self.metrics.observe("chat_total", result.timings_ms["total"])
        if "llm" in result.timings_ms:
            self.metrics.observe("llm_call", result.timings_ms["llm"])
        log.info(
            "chat",
            extra={
                "fields": {
                    "user": hashlib.sha256(user_id.encode()).hexdigest()[:10],  # não loga ID cru
                    "fallback": result.fallback_reason,
                    "cached": result.cached,
                    "items": [i.product_id for i in result.items],
                    "total_ms": result.timings_ms["total"],
                }
            },
        )
        return result


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)
