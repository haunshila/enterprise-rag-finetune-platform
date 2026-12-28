from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

from rag.retriever import HybridRetriever, RetrievalMode

QUESTIONS_PATH = Path("eval/rag_questions.jsonl")
REPORT_PATH = Path("eval/rag_benchmark.md")
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.35"))
MODES: list[RetrievalMode] = ["dense", "hybrid", "hybrid_rerank"]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((p / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def evaluate_mode(
    retriever: HybridRetriever,
    questions: list[dict],
    mode: RetrievalMode,
    top_k: int = 5,
) -> dict:
    hits = 0
    rr_sum = 0.0
    answerable_count = 0
    unanswerable_count = 0
    abstain_correct = 0
    rbac_leaks = 0
    latencies: list[float] = []

    for q in questions:
        res = retriever.retrieve(
            query=q["query"],
            roles=[q["role"]],
            mode=mode,
            top_k=top_k,
        )
        latencies.append(round(res.retrieval_ms + res.rerank_ms, 2))

        for chunk in res.chunks:
            if q["role"] not in chunk.allowed_roles:
                rbac_leaks += 1

        if q["answerable"]:
            answerable_count += 1
            doc_ids = [c.doc_id for c in res.chunks]
            expected = q["expected_doc_id"]
            if expected in doc_ids:
                hits += 1
                rank = doc_ids.index(expected) + 1
                rr_sum += 1.0 / rank
        else:
            unanswerable_count += 1
            # For reranked mode evaluate circuit-breaker threshold; otherwise track top score
            if mode == "hybrid_rerank" and res.top_score < MIN_RERANK_SCORE:
                abstain_correct += 1

    hit_at_5 = round((hits / answerable_count) * 100, 1) if answerable_count else 0.0
    mrr_at_5 = round(rr_sum / answerable_count, 4) if answerable_count else 0.0
    abstain_pct = (
        round((abstain_correct / unanswerable_count) * 100, 1)
        if mode == "hybrid_rerank" and unanswerable_count
        else None
    )

    return {
        "mode": mode,
        "hit_at_5": hit_at_5,
        "mrr_at_5": mrr_at_5,
        "rbac_leaks": rbac_leaks,
        "abstain_pct": abstain_pct,
        "p50_ms": round(percentile(latencies, 50), 1),
        "p95_ms": round(percentile(latencies, 95), 1),
        "mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
    }


def write_report(results: list[dict], total_questions: int) -> None:
    lines = [
        "# RAG Retrieval Benchmark Report (`v0.1.0-rag`)",
        "",
        f"- **Dataset:** `{QUESTIONS_PATH}` ({total_questions} questions: 15 security, 15 engineering, 10 public, 10 unanswerable)",
        f"- **Circuit Breaker Threshold:** `MIN_RERANK_SCORE={MIN_RERANK_SCORE}`",
        "- **Stage-1 Pool:** Top-30 candidates (`bge-small-en-v1.5` + `Qdrant/bm25` via RRF) · **Stage-2:** `cross-encoder/ms-marco-MiniLM-L6-v2` -> Top-5",
        "",
        "## Mode Comparison",
        "",
        "| Retrieval Mode | Hit@5 (%) | MRR@5 | RBAC Leaks | Abstention Acc (%) | P50 Latency (ms) | P95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in results:
        abstain_str = f"{r['abstain_pct']}%" if r["abstain_pct"] is not None else "N/A (no reranker)"
        lines.append(
            f"| `{r['mode']}` | **{r['hit_at_5']}%** | `{r['mrr_at_5']}` | "
            f"`{r['rbac_leaks']}` | {abstain_str} | `{r['p50_ms']}` | `{r['p95_ms']}` |"
        )

    lines.extend(
        [
            "",
            "## Key Architectural Observations",
            "- Compare `dense` vs. `hybrid` on exact identifier queries (`LLM01`–`LLM10`, `grad_checkpoint`, `mlx_lm.server`).",
            "- Compare `hybrid` vs. `hybrid_rerank` for MRR@5 lift and P95 cross-encoder latency cost.",
            "- Confirm `RBAC Leaks = 0` across every mode and role (`public`, `engineering`, `security`).",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report to {REPORT_PATH}")


def main() -> None:
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {QUESTIONS_PATH}. Run `uv run python eval/build_questions.py` first."
        )

    questions = [
        json.loads(line)
        for line in QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    retriever = HybridRetriever()

    results: list[dict] = []
    for mode in MODES:
        print(f"Benchmarking mode='{mode}' on {len(questions)} questions...")
        metrics = evaluate_mode(retriever, questions, mode=mode, top_k=5)
        results.append(metrics)
        print(
            f"  Hit@5={metrics['hit_at_5']}% | MRR@5={metrics['mrr_at_5']} | "
            f"RBAC leaks={metrics['rbac_leaks']} | P50={metrics['p50_ms']}ms | P95={metrics['p95_ms']}ms"
        )

    write_report(results, len(questions))


if __name__ == "__main__":
    main()
