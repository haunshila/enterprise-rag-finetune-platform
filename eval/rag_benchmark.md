# RAG Retrieval Benchmark Report (`v0.1.0-rag`)

- **Dataset:** `eval/rag_questions.jsonl` (50 questions: 15 security, 15 engineering, 10 public, 10 unanswerable)
- **Circuit Breaker Threshold:** `MIN_RERANK_SCORE=0.35`
- **Stage-1 Pool:** Top-30 candidates (`bge-small-en-v1.5` + `Qdrant/bm25` via RRF) · **Stage-2:** `cross-encoder/ms-marco-MiniLM-L6-v2` -> Top-5

## Mode Comparison

| Retrieval Mode | Hit@5 (%) | MRR@5 | RBAC Leaks | Abstention Acc (%) | P50 Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | **97.5%** | `0.9437` | `0` | N/A (no reranker) | `13.6` | `18.8` |
| `hybrid` | **97.5%** | `0.905` | `0` | N/A (no reranker) | `12.8` | `20.8` |
| `hybrid_rerank` | **95.0%** | `0.9167` | `0` | 100.0% | `403.1` | `522.4` |

## Key Architectural Observations
- Compare `dense` vs. `hybrid` on exact identifier queries (`LLM01`–`LLM10`, `grad_checkpoint`, `mlx_lm.server`).
- Compare `hybrid` vs. `hybrid_rerank` for MRR@5 lift and P95 cross-encoder latency cost.
- Confirm `RBAC Leaks = 0` across every mode and role (`public`, `engineering`, `security`).
