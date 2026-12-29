# Production Readiness Guide — Enterprise AI Policy Platform (`v1.0.0` → Cloud-Native)

> **Core Architectural Boundary:**
> * **`enterprise-rag-finetune-platform`** serves all production traffic: hybrid RAG, pre-retrieval RBAC, async policy gateway, distributed caching, guardrails, and observability.
> * **`mlx-llm-finetune-lab`** remains strictly an **offline lab** for dataset versioning, QLoRA/DoRA experiments, and held-out benchmark baselines.
> * **Zero Local Serving in Production:** Local `mlx_lm.server` (`:8080`) is replaced by hosted, OpenAI-compatible inference APIs with automatic circuit-breaker failover, eliminating single-GPU head-of-line queueing (`0.42 req/s` / `19.4s` P95 at `c=4`).

---

## 1. Target Cloud-Native Architecture ($0/Month Free Tier)

```mermaid
flowchart LR
    U[Enterprise Users & Clients] --> CF[Identity & Edge Layer<br/>Cloudflare Zero Trust / OIDC RS256 JWKS]
    CF --> GW[FastAPI Policy Gateway<br/>Render Free Web Service<br/>Async httpx · Guardrails · Rate Limit]
    GW <--> RD[(Upstash Redis Free<br/>Role-Scoped SHA-256 Cache<br/>& Token-Bucket Limits)]
    GW --> RAG[Hybrid RAG Pipeline<br/>Dense + BM25 RRF · RBAC Pre-Filter · Reranker]
    RAG --> QD[(Qdrant Cloud Free<br/>TLS · API Key · Alias: enterprise_docs_active)]
    GW --> LLM1[Primary Hosted LLM<br/>Groq / OpenRouter Free<br/>OpenAI-Compatible API]
    GW -. Circuit-Breaker Failover .-> LLM2[Secondary Fallback LLM<br/>OpenAI / Gemini Flash / OpenRouter]
    GW --> OBS[Observability & Evals<br/>Grafana Cloud / Langfuse Free · GitHub Actions]
```

### Free-Tier Stack & Limits

| Layer | Local Capstone (`v1.0.0`) | Production-Ready Service ($0/mo) | Current Limits & Caveats |
| :--- | :--- | :--- | :--- |
| **Vector DB (RAG)** | Local Docker Qdrant (`recreate_collection`) | **Qdrant Cloud Free** | Single node (`0.5 vCPU`, `1 GB RAM`, `4 GB disk`), TLS & encryption at rest included, no uptime SLA or automated backups. |
| **Cache & Rate Limit** | In-memory `OrderedDict` | **Upstash Redis Free** | `250 MB` data size, `500,000` commands/month. Shared across restarts and replicas. |
| **Gateway Hosting** | Local `uvicorn :8000` | **Render Free Web Service** | `0.1 CPU`, `512 MB RAM`, `750` instance hours/month, `5 GB` outbound bandwidth/month, managed TLS. Spins down after 15 min idle (~50–60s cold start); single instance only (always-on starts at `$7/mo`). |
| **Auth / Identity** | Local HS256 secret (`/auth/token`) | **Cloudflare Zero Trust Free** or **RS256 JWKS** | Free identity-aware access (up to 50 users) or asymmetric OIDC verification with issuer/audience checks. |
| **LLM Inference** | Local `mlx_lm.server` (`:8080`) | **Groq / OpenRouter Free** (primary) + fallback | Rate-limited free tiers; zero GPU management; OpenAI-compatible `/v1/chat/completions` contract. |
| **Observability & CI** | Local `ops/telemetry_events.jsonl` | **Grafana Cloud / Langfuse Free** + GitHub Actions | Replaces local JSONL logs with live latency, token, cost dashboards, and PR regression checks. |

---

## 2. Gap Analysis: Local Capstone vs. Production-Ready

| Layer | Local Capstone Baseline (`v1.0.0`) | Observed Limitation / Risk | Production-Ready Upgrade ($0/mo Free Tier) |
| :--- | :--- | :--- | :--- |
| **LLM Inference** | Local Apple Silicon `mlx_lm.server` (`:8080`) | Single-worker head-of-line queuing: `0.42 req/s`, `7.7s` P50, `19.4s` P95 at `c=4`. | **Groq / OpenRouter Free** (primary) → **OpenAI / Gemini Flash** (circuit-breaker fallback). |
| **Vector Database** | Local Docker Qdrant with `recreate_collection` | Downtime on re-index; no TLS or API-key auth; single-laptop failure domain. | **Qdrant Cloud Free** with TLS, API key, incremental upserts, and atomic alias swaps (`enterprise_docs_active`). |
| **Auth & Identity** | Local HS256 dev secret + `/auth/token` mock IdP | Shared symmetric secret; mock token issuer cannot be exposed publicly. | **Cloudflare Zero Trust Free** or **OIDC / RS256 JWKS** verification; disable `/auth/token` in prod. |
| **Cache & Rate Limit** | In-memory `OrderedDict` TTL cache | Lost on restart; not shared across replicas; no per-user rate limiting. | **Upstash Redis Free**: role-scoped SHA-256 cache + per-user token-bucket limit (`20 req/min/user`). |
| **Gateway Hosting** | Local `uvicorn gateway.app:app --port 8000` | Sync route handlers block worker threads during upstream LLM I/O; no public TLS. | **Render Free Web Service** running `async def` FastAPI routes + `httpx.AsyncClient`. |
| **Observability** | Local `ops/telemetry_events.jsonl` file | No live dashboards, alerting, or historical retention across deployments. | **Grafana Cloud / Langfuse Free** + GitHub Actions regression gates on every PR. |
| **Fine-Tuned Model** | 600-row, 18-template synthetic dataset (`val_loss=0.000`) | Overfits synthetic templates; unvalidated on unseen enterprise phrasing. | Expand to diverse, unseen documents + adversarial unanswerables before promoting to serverless vLLM (Modal / RunPod / Together). |

---

## 3. Environment Configuration (`.env` / Render Dashboard)

Switching off local MLX serving requires **zero code changes** to retrieval, RBAC, or guardrail logic—only environment variables:

```env
# Runtime Environment
ENV=production

# Vector Database (Qdrant Cloud Free)
QDRANT_URL=https://<your-cluster>.cloud.qdrant.io
QDRANT_API_KEY=<your-qdrant-api-key>
QDRANT_COLLECTION=enterprise_docs_active

# Distributed Cache & Rate Limiting (Upstash Redis Free)
REDIS_URL=rediss://default:<your-password>@<your-endpoint>.upstash.io:6379

# Primary Hosted LLM (OpenAI-Compatible)
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=<your-groq-api-key>
LLM_MODEL=llama-3.1-8b-instant

# Secondary Fallback LLM (Circuit-Breaker Target)
FALLBACK_LLM_BASE_URL=https://openrouter.ai/api/v1
FALLBACK_LLM_API_KEY=<your-openrouter-api-key>
FALLBACK_LLM_MODEL=meta-llama/llama-3.1-8b-instruct:free

# Security & Circuit Breaker
JWT_JWKS_URL=https://<your-idp>/.well-known/jwks.json
JWT_ISSUER=https://<your-idp>/
JWT_AUDIENCE=enterprise-rag-gateway
MIN_RERANK_SCORE=0.35
```

---

## 4. Production Hardening Standards (Layer by Layer)

### A. Retrieval & Data Plane (`rag/`)
* **Pre-Retrieval RBAC:** Extract verified `roles` strictly from JWT claims and pass `allowed_roles` as a mandatory Qdrant keyword payload filter **before** RRF fusion and cross-encoder reranking.
* **Atomic Collection Aliases:** Never run `recreate_collection` on live traffic. Ingest into versioned collections (`enterprise_docs_vN`), run evaluation and RBAC checks, and atomically swap the `enterprise_docs_active` alias for zero-downtime updates and rollbacks.
* **Incremental Ingestion:** Track `doc_hash` and `updated_at` in payload metadata to upsert only modified chunks and prune deleted documents.

### B. Security, Identity & Guardrails (`gateway/`)
* **Disable Mock Auth in Prod:** Register `/auth/token` only when `ENV == "dev"`.
* **Asymmetric Token Validation:** Replace the shared HS256 dev secret with `RS256` signature verification against `JWT_JWKS_URL`, enforcing `iss`, `aud`, and `exp` claims.
* **Two-Stage Guardrails:**
  1. **Input Screening:** Cap payload length (`MAX_QUERY_CHARS=1000`) and reject direct prompt-injection patterns (`ignore previous instructions`, `reveal system prompt`, `bypass rbac`, `dump secrets`) before querying Qdrant or the LLM.
  2. **Context Screening:** Scan retrieved chunks for indirect prompt-injection attempts and wrap chunks as untrusted data blocks in the system prompt.
  3. **Output Sanitization:** Redact accidental secret patterns (`sk-[A-Za-z0-9]{16,}` → `[REDACTED_KEY]`) and strip any `[doc_id:chunk_id]` citations not present in the retrieved context.
* **Role-Scoped Caching:** Partition every Redis cache key by role set so restricted responses never leak across RBAC boundaries:
  ```text
  cache_key = "rag:v1:" + SHA256(f"{sorted(set(roles))}|{mode}|{top_k}|{normalized_query}")
  ```

### C. Resilience, Async I/O & Rate Limiting
* **Async End-to-End:** Use `async def` FastAPI routes with a shared `httpx.AsyncClient` pool so slow upstream LLM calls do not block worker threads.
* **Circuit-Breaker Failover:** Set a strict primary timeout (e.g., `10s`) and automatically fail over to `FALLBACK_LLM_BASE_URL` on timeout, HTTP `429`, or `5xx` responses.
* **Low-Confidence Abstention:** Short-circuit queries whose top reranker score falls below `MIN_RERANK_SCORE=0.35` before calling the LLM to reduce hallucination and save tokens.
* **Token-Bucket Rate Limiting:** Enforce `20 req/min/user` in Upstash Redis to guard against unbounded consumption (`OWASP LLM06`).
* **Health & Readiness Probes:** Expose `/healthz` (liveness) and `/readyz` (Qdrant + Redis connectivity ping) for platform routing.

### D. Offline Model Adaptation & Promotion (`mlx-llm-finetune-lab`)
* Keep `mlx-llm-finetune-lab` strictly offline for dataset curation, reproducible QLoRA training, and held-out benchmarking.
* Expand beyond synthetic template data (`val_loss=0.000` on 18 templates) using diverse, unseen documents, paraphrased queries, and adversarial unanswerables before promoting any fine-tuned adapter to serverless vLLM (Modal, RunPod, or Together).
* Enforce automated CI regression gates comparing any candidate adapter against the locked baseline on JSON validity, exact citation accuracy, and abstention accuracy before deployment.

### E. Observability & CI/CD (`ops/` & `.github/`)
* **Structured Telemetry:** Emit JSON logs with `request_id`, `user_id`, `roles`, `model_target`, `cache_hit`, `fallback_triggered`, `retrieval_ms`, `rerank_ms`, `llm_ms`, `total_ms`, `prompt_tokens`, `completion_tokens`, and `est_cost_usd`.
* **Dashboards & Alerting:** Stream metrics and traces to Grafana Cloud Free or Langfuse Free, alerting on elevated `5xx` rates, `429` failover spikes, or P95 latency breaches.
* **PR Gates:** Run `ruff check .` and `pytest -m "not hardware" -v` on every pull request in GitHub Actions.

---

## 5. OWASP LLM Top 10 Threat Model Summary

| Threat Category | Attack Vector / Risk | Architectural Mitigation | Verification Artifact |
| :--- | :--- | :--- | :--- |
| **Unauthorized Document Retrieval** | `public` user queries restricted `security` or `engineering` policies via semantic similarity. | Mandatory pre-retrieval RBAC filter on Qdrant `allowed_roles` index before RRF fusion and reranking. | `tests/test_rbac.py` (0 leaks) |
| **Direct & Indirect Prompt Injection** | Malicious instructions in user prompts or ingested Markdown attempt to override system instructions. | Two-stage guardrails in the policy gateway; retrieved chunks wrapped as untrusted data blocks. | `gateway/guardrails.py` unit tests |
| **Sensitive Information Disclosure** | Model leaks raw metadata, chunk boundaries, or credentials in generated output. | Output schema validator + secret redaction regex + strict allowed citation filtering. | `gateway/app.py` output sanitizer |
| **Vector & Data Poisoning** | Tampered or low-quality documents degrade retrieval accuracy or inject false citations. | Manifest-driven ingestion, versioned collections, and automated eval checks prior to alias swap. | `eval/rag_benchmark.md` |
| **Unbounded Consumption / DoS** | Expensive queries or oversized contexts spike latency and token costs. | Token caps, top-K truncation, Redis token-bucket rate limiting, and role-scoped TTL caching. | `ops/load_test_report.md` |

---

## 6. Target SLOs & Independent Rollback Matrix

### Target SLOs
* **Availability:** `99.5%` (with primary + fallback LLM failover; note Render Free sleeps after 15 min idle unless upgraded to `$7/mo` always-on)
* **Retrieval + Rerank P95:** `< 250 ms`
* **End-to-End P50 / P95 (Uncached):** `< 1.5 s` / `< 3.5 s`
* **Cache Hit Latency P95:** `< 80 ms`
* **RBAC Cross-Role Leak Rate:** `0%` (verified by `tests/test_rbac.py`)

### Independent Rollback Matrix

| Component | Failure Mode | Promotion Gate | Zero-Downtime Rollback Action |
| :--- | :--- | :--- | :--- |
| **Vector Index** (`enterprise_docs_vN`) | Bad chunking or poisoned docs | 50-question eval + `0` RBAC leaks | Atomically repoint Qdrant alias `enterprise_docs_active` → `enterprise_docs_vN-1`. |
| **LLM Provider / Model** | Outage, `429` rate limit, or regression | Held-out `test.jsonl` JSON/citation check | Swap `LLM_BASE_URL` / `LLM_MODEL` in Render env vars (no re-indexing). |
| **Policy Gateway** (`gateway/app.py`) | Bug in guardrails, auth, or routing | Green CI (`ruff` + `pytest -m "not hardware"`) | Roll back Render deployment to previous Git tag (`v1.0.0-capstone`). |

---

## 7. Production Readiness Go-Live Checklist
* [ ] **No local serving in prod:** `LLM_BASE_URL` and `FALLBACK_LLM_BASE_URL` point to hosted OpenAI-compatible APIs.
* [ ] **Secrets isolated:** Zero API keys, JWT secrets, or `.env` files committed to Git; all injected via Render environment variables.
* [ ] **Auth hardened:** `/auth/token` disabled when `ENV != dev`; `RS256/JWKS` or Cloudflare Zero Trust enabled.
* [ ] **RBAC verified:** Automated tests confirm `public` tokens receive `0` restricted chunks and Redis keys include `sorted(roles)`.
* [ ] **Zero-downtime index:** Ingestion writes to `enterprise_docs_vN` and swaps the `enterprise_docs_active` alias.
* [ ] **Failover tested:** `tests/test_failover.py` verifies automatic switch to `FALLBACK_LLM_BASE_URL` on timeout, `429`, and `5xx`.
* [ ] **Observability live:** Latency (`retrieval_ms`, `rerank_ms`, `llm_ms`), tokens, cache hit rate, and estimated cost stream to Grafana Cloud or Langfuse.
* [ ] **Load test re-run:** `ops/load_test.py` executed against the live HTTPS Render URL with updated P50/P95 results committed.
