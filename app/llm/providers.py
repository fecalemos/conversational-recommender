"""Abstração do provedor de LLM.

O serviço depende só do protocolo `LLMProvider`. Isso permite:
- trocar de provedor/modelo sem mexer no domínio;
- rodar testes e demo offline com `FakeProvider` (sem chave, sem custo).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str) -> LLMResponse: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str, timeout_s: float, max_tokens: int) -> None:
        import anthropic  # import tardio: só é exigido quando o provedor real é usado

        self.model = model
        self.max_tokens = max_tokens
        # 1 retry no máximo: em jornada conversacional, latência importa mais
        # do que insistir — se falhar, o serviço cai no fallback do pipeline.
        self.client = anthropic.Anthropic(timeout=timeout_s, max_retries=1)

    def complete(self, system: str, user: str) -> LLMResponse:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in msg.content if block.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=msg.usage.input_tokens,
            output_tokens=msg.usage.output_tokens,
            model=msg.model,
        )


class FakeProvider:
    """Provedor determinístico para testes e demo offline.

    Sem `script`, escolhe os 3 primeiros candidatos do prompt e devolve JSON
    válido. Com `script`, devolve (ou lança) cada item em sequência.
    """

    name = "fake"

    def __init__(self, script: list[str | Exception | Callable[[str], str]] | None = None) -> None:
        self.script = list(script or [])
        self.calls = 0

    def complete(self, system: str, user: str) -> LLMResponse:
        self.calls += 1
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
            text = step(user) if callable(step) else step
        else:
            ids = re.findall(r'"id": "(P\d+)"', user)[:3]
            text = json.dumps(
                {
                    "reply": "Separei algumas opções que combinam com o seu pedido.",
                    "items": [{"product_id": pid, "reason": "Combina com o seu histórico."} for pid in ids],
                },
                ensure_ascii=False,
            )
        return LLMResponse(text=text, input_tokens=len(user) // 4, output_tokens=len(text) // 4, model="fake")


def build_provider(settings) -> LLMProvider:
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(settings.llm_model, settings.llm_timeout_s, settings.llm_max_tokens)
    if settings.llm_provider == "fake":
        return FakeProvider()
    raise ValueError(f"LLM_PROVIDER desconhecido: {settings.llm_provider}")
