"""Métricas em memória, cache com TTL e log estruturado.

Em produção: Prometheus/OpenTelemetry para métricas e Redis para cache.
Aqui ficam em memória para o projeto rodar com um único comando.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from typing import Any


class Metrics:
    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()
        self.counters: Counter = Counter()
        self.latencies: dict[str, deque] = {}
        self._window = window

    def incr(self, name: str, value: float = 1) -> None:
        with self._lock:
            self.counters[name] += value

    def observe(self, name: str, value_ms: float) -> None:
        with self._lock:
            self.latencies.setdefault(name, deque(maxlen=self._window)).append(value_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lat = {name: _percentiles(list(values)) for name, values in self.latencies.items()}
            return {"counters": dict(self.counters), "latency_ms": lat}


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)

    def pct(q: float) -> float:
        return round(s[min(len(s) - 1, int(q * len(s)))], 2)

    return {"p50": pct(0.50), "p95": pct(0.95), "max": round(s[-1], 2), "n": len(s)}


class TTLCache:
    def __init__(self, ttl_s: float, max_entries: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (self._clock() + self.ttl_s, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, ensure_ascii=False)


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO)
