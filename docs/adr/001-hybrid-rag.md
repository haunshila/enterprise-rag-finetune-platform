# ADR-001: Hybrid Search (Dense + BM25 RRF) with Cross-Encoder Reranking

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
Enterprise queries mix conceptual questions with exact technical identifiers (`LLM01`–`LLM10`, `grad_checkpoint`, `mlx_lm.server`). Dense embeddings alone underperform on exact identifiers, while keyword search misses paraphrased intent.

## Decision
Use Qdrant as a single store for dense (`BAAI/bge-small-en-v1.5`) and sparse (`Qdrant/bm25`) vectors fused via Reciprocal Rank Fusion (RRF, top-30 pool), followed by local cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2`) to top-5. Apply a configurable `MIN_RERANK_SCORE=0.35` circuit breaker to abstain on out-of-domain queries.

## Trade-offs & Consequences
- **Pros:** Stronger recall on mixed conceptual + exact-ID queries in one database container; built-in abstention reduces hallucination risk.
- **Cons:** Cross-encoder reranking adds per-request latency compared to dense-only retrieval.
