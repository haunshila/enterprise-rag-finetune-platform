from __future__ import annotations

from pathlib import Path

from ops.telemetry import (
    RoleScopedTTLCache,
    TelemetryEvent,
    estimate_cost_usd,
    record_event,
)


def test_cache_isolates_roles() -> None:
    cache = RoleScopedTTLCache(max_size=10, ttl_seconds=60)
    sec_key = cache.make_key("How to mitigate LLM09?", ["security"], "hybrid_rerank", 5)
    pub_key = cache.make_key("How to mitigate LLM09?", ["public"], "hybrid_rerank", 5)

    assert sec_key != pub_key
    cache.set(sec_key, {"answer": "restricted security guidance"})
    assert cache.get(sec_key) == {"answer": "restricted security guidance"}
    assert cache.get(pub_key) is None
    assert cache.hits == 1
    assert cache.misses == 1


def test_estimate_cost_and_record_event(tmp_path: Path) -> None:
    assert estimate_cost_usd("mlx_ft", 1000, 200) == 0.0
    hosted = estimate_cost_usd("hosted_fallback", 1000, 500)
    assert hosted > 0.0

    log_file = tmp_path / "events.jsonl"
    record_event(
        TelemetryEvent(
            timestamp=1.0,
            user_id="alice",
            roles=["security"],
            model_target="mlx_ft",
            cache_hit=False,
            fallback_triggered=False,
            retrieval_ms=12.0,
            rerank_ms=30.0,
            llm_ms=1500.0,
            total_ms=1542.0,
            prompt_tokens=90,
            completion_tokens=40,
            est_cost_usd=0.0,
        ),
        log_path=log_file,
    )
    assert log_file.exists()
    assert '"user_id": "alice"' in log_file.read_text(encoding="utf-8")
