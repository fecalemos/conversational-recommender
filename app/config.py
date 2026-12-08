from __future__ import annotations

import os
from dataclasses import dataclass


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "fake"  # "anthropic" | "fake"
    llm_model: str = "claude-haiku-5-5"
    llm_timeout_s: float = 8.0
    llm_max_tokens: int = 600
    # Preço em USD por milhão de tokens — preencha com a tabela atual do provedor.
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    candidates_k: int = 15  # quantos candidatos do pipeline entram no prompt
    max_items_in_reply: int = 3
    cache_ttl_s: float = 300.0
    cache_max_entries: int = 1024

    @classmethod
    def from_env(cls) -> Settings:
        has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "anthropic" if has_key else "fake"),
            llm_model=os.getenv("LLM_MODEL", cls.llm_model),
            llm_timeout_s=_float("LLM_TIMEOUT_S", cls.llm_timeout_s),
            llm_max_tokens=int(_float("LLM_MAX_TOKENS", cls.llm_max_tokens)),
            price_input_per_mtok=_float("LLM_PRICE_INPUT_PER_MTOK", 0.0),
            price_output_per_mtok=_float("LLM_PRICE_OUTPUT_PER_MTOK", 0.0),
            candidates_k=int(_float("CANDIDATES_K", cls.candidates_k)),
            cache_ttl_s=_float("CACHE_TTL_S", cls.cache_ttl_s),
        )
