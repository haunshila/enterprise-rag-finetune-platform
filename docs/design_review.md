# Enterprise AI Architecture — 5-Slide Design Review (`v1.0.0-capstone`)

## Slide 1: Problem & Decoupled Architecture
- **Goal:** Production-grade Enterprise RAG + Fine-Tuning platform running locally on Apple Silicon with strict RBAC and observability.
- **Boundary:** Two independent repositories:
  - `enterprise-rag-finetune-platform` (Qdrant Hybrid RAG, RBAC, 5-layer FastAPI Policy Gateway, Telemetry, Load Testing)
  - `mlx-llm-finetune-lab` (Versioned Datasets, MLX QLoRA Training, Held-Out Benchmarks, Native Metal Serving)
- **Why decoupled:** Update knowledge in Qdrant without retraining models; roll back LoRA adapters without re-indexing documents.

## Slide 2: Retrieval & Security (Day 1)
- **Hybrid Search + Reranking:** Dense (`BAAI/bge-small-en-v1.5`) + Sparse (`Qdrant/bm25`) fused via RRF (top-30), reranked with `cross-encoder/ms-marco-MiniLM-L6-v2` (top-5).
- **Pre-Retrieval RBAC:** Verified HS256 JWT roles passed as mandatory Qdrant `allowed_roles` keyword filter before fusion/reranking (`0` restricted leaks).
- **Circuit Breaker:** Requests below `MIN_RERANK_SCORE=0.35` abstain cleanly before reaching the LLM.

## Slide 3: Model Adaptation Economics (Day 2 — `mlx-llm-finetune-lab`)
| Metric | Base (`Qwen3-4B-4bit`) | Fine-Tuned (`qlora_v1`) | Delta |
| :--- | :---: | :---: | :---: |
| **JSON Valid %** | 51.7% | **100.0%** | +48.3 pts |
| **Exact Citation %** | 28.3% | **100.0%** | +71.7 pts |
| **Abstention Accuracy %** | 0.0% | **100.0%** | +100.0 pts |
| **Avg Completion Tokens** | 224.7 | **41.6** | **-81.5%** |
| **P50 Latency (ms)** | 9,084.9 | **1,825.7** | **-79.9%** |
| **P95 Latency (ms)** | 10,284.0 | **2,146.7** | **-79.1%** |

*Note: `val_loss=0.000` on 600 synthetic examples (18 templates) confirms pipeline adherence; production generalization requires unseen documents and paraphrased queries.*

## Slide 4: Policy Gateway, Telemetry & Load Testing (Day 3)
- **5-Layer Flow:** JWT Auth → Input Guardrails → RBAC Hybrid Retriever → Decoupled Model Router (`mlx_ft` / `hosted_fallback`) → Output Sanitizer.
- **Load Test (`ops/load_test_report.md`, 12 reqs @ concurrency 4):**
  - **9 / 12 HTTP 200 OK**, **3 fallback triggers** (out-of-domain queries intercepted before LLM)
  - **0.42 req/s**, **P50: 7,709.5 ms**, **P95: 19,388.8 ms** (head-of-line queueing on single local Metal worker)
  - **Est. API Cost:** `$0.00 / 1k req` (local MLX compute)
- **Role-Scoped Cache:** SHA-256 hash of `sorted(roles) + mode + top_k + normalized_query` prevents cross-role cache leaks.

## Slide 5: Governance, Threat Model & Rollback
- **MADRs:** `docs/adr/001-hybrid-rag.md`, `002-qlora-vs-rag.md`, `003-rbac-pre-filtering.md`.
- **Threat Model:** Covers unauthorized retrieval, prompt injection, hidden context exposure, vector poisoning, unbounded consumption, and unauthenticated local MLX server.
- **Independent Rollback:** Repoint Qdrant alias (`vN` → `vN-1`) for zero-restart index rollback, or restart `mlx_lm.server` with `--adapter-path adapters/vN-1` for zero-reindex model rollback.
