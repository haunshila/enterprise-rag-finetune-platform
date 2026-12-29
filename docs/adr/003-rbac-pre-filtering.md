# ADR-003: Retrieval-Time RBAC Pre-Filtering & Role-Scoped Caching

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
Multi-role enterprise corpora (`public`, `engineering`, `security`) risk cross-role leakage if authorization is checked only after retrieval or only at the LLM prompt layer.

## Decision
Extract verified roles strictly from signed HS256 JWT bearer tokens at the FastAPI policy gateway (`gateway/auth.py`). Pass roles as a mandatory Qdrant keyword payload pre-filter (`allowed_roles`) before RRF fusion and reranking. Partition the TTL response cache (`ops/telemetry.py`) by SHA-256 hash of `sorted(roles) + mode + top_k + normalized_query`.

## Trade-offs & Consequences
- **Pros:** Prevents restricted chunks from entering the LLM context or leaking through shared cache hits. Keeps `mlx_lm.server` isolated behind the policy gateway.
- **Cons:** Slightly higher cache miss rate across distinct role combinations compared to a global query cache.
