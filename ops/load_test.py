from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from pathlib import Path

import httpx

REPORT_PATH = Path("ops/load_test_report.md")

SAMPLE_QUERIES = [
    ("security", "How do you mitigate LLM09 Vector and Embedding Weaknesses?"),
    ("engineering", "How does grad_checkpoint help reduce memory in MLX LoRA?"),
    ("public", "What are the key features of FastAPI?"),
    ("public", "What is the recipe for chocolate chip cookies?"),
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((p / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


async def run_load_test(base_url: str, total_requests: int, concurrency: int) -> None:
    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        tokens: dict[str, str] = {}
        for role in ("public", "engineering", "security"):
            resp = await client.post(
                "/auth/token",
                json={"user_id": f"loadtest_{role}", "roles": [role]},
            )
            resp.raise_for_status()
            tokens[role] = resp.json()["access_token"]

        sem = asyncio.Semaphore(concurrency)
        latencies: list[float] = []
        status_codes: list[int] = []
        fallbacks = 0
        prompt_tokens = 0
        completion_tokens = 0

        async def send_one(idx: int) -> None:
            nonlocal fallbacks, prompt_tokens, completion_tokens
            role, query = SAMPLE_QUERIES[idx % len(SAMPLE_QUERIES)]
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post(
                    "/v1/query",
                    headers={"Authorization": f"Bearer {tokens[role]}"},
                    json={"query": query},
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                latencies.append(elapsed_ms)
                status_codes.append(resp.status_code)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("fallback_triggered"):
                        fallbacks += 1
                    prompt_tokens += int(data.get("prompt_tokens", 0))
                    completion_tokens += int(data.get("completion_tokens", 0))

        t_wall = time.perf_counter()
        await asyncio.gather(*(send_one(i) for i in range(total_requests)))
        wall_s = time.perf_counter() - t_wall

    ok_count = sum(1 for c in status_codes if c == 200)
    err_count = len(status_codes) - ok_count
    rps = round(len(status_codes) / wall_s, 2) if wall_s > 0 else 0.0
    p50 = round(percentile(latencies, 50), 1)
    p95 = round(percentile(latencies, 95), 1)
    mean_ms = round(statistics.mean(latencies), 1) if latencies else 0.0
    avg_pt = round(prompt_tokens / ok_count, 1) if ok_count else 0.0
    avg_ct = round(completion_tokens / ok_count, 1) if ok_count else 0.0

    lines = [
        "# Policy Gateway Load Test Report (`ops/load_test_report.md`)",
        "",
        f"- **Target:** `{base_url}/v1/query`",
        f"- **Total Requests:** {total_requests} · **Concurrency:** {concurrency} · **Wall Time:** {wall_s:.2f}s",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :---: |",
        f"| **HTTP 200 OK / Errors** | `{ok_count}` / `{err_count}` |",
        f"| **Throughput (req/s)** | `{rps}` |",
        f"| **P50 End-to-End Latency (ms)** | `{p50}` |",
        f"| **P95 End-to-End Latency (ms)** | `{p95}` |",
        f"| **Mean Latency (ms)** | `{mean_ms}` |",
        f"| **Fallback Triggered Count** | `{fallbacks}` |",
        f"| **Avg Prompt Tokens / Req** | `{avg_pt}` |",
        f"| **Avg Completion Tokens / Req** | `{avg_ct}` |",
        "| **Est. API Cost / 1k Req (local MLX)** | `$0.00` |",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved load test report to {REPORT_PATH}")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run async httpx load test against /v1/query")
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(run_load_test(args.base_url, args.requests, args.concurrency))


if __name__ == "__main__":
    main()
