from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

LOG_PATH = Path(os.getenv("TELEMETRY_LOG_PATH", "ops/telemetry_events.jsonl"))

# Indicative fallback pricing per 1K tokens (local MLX compute = $0.00 API spend)
MODEL_PRICING_PER_1K: dict[str, tuple[float, float]] = {
    "mlx_ft": (0.0, 0.0),
    "hosted_fallback": (0.00015, 0.00060),  # (input, output) indicative USD
}


def estimate_cost_usd(
    model_target: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1K.get(model_target, (0.0, 0.0))
    cost = (prompt_tokens / 1000.0) * in_rate + (completion_tokens / 1000.0) * out_rate
    return round(cost, 6)


@dataclass
class TelemetryEvent:
    timestamp: float
    user_id: str
    roles: list[str]
    model_target: str
    cache_hit: bool
    fallback_triggered: bool
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    est_cost_usd: float


def record_event(event: TelemetryEvent, log_path: Path = LOG_PATH) -> None:
    """Append a structured JSONL telemetry record."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(event)) + "\n")


class RoleScopedTTLCache:
    """In-memory LRU + TTL response cache partitioned strictly by RBAC roles."""

    def __init__(self, max_size: int = 256, ttl_seconds: int = 300) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(query: str, roles: list[str], mode: str, top_k: int) -> str:
        norm_query = " ".join(query.lower().strip().split())
        norm_roles = ",".join(sorted({r.strip() for r in roles}))
        raw = f"{norm_roles}|{mode}|{top_k}|{norm_query}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            self._store.pop(key, None)
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return value

    def set(self, key: str, value: dict) -> None:
        expires_at = time.time() + self.ttl_seconds
        self._store[key] = (expires_at, value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    @property
    def hit_rate_pct(self) -> float:
        total = self.hits + self.misses
        return round((self.hits / total) * 100, 1) if total else 0.0
