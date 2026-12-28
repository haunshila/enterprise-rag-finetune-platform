# enterprise-rag-finetune-platform

> **Live Sprint Board:** [AI Architect 3-Day Sprint](https://github.com/users/haunshila/projects/2)

Enterprise RAG, RBAC security, policy gateway, telemetry, and reference architecture repository (Days 1 & 3).
Companion model adaptation repository: `mlx-llm-finetune-lab` (Day 2).

## System Architecture
```mermaid
flowchart LR
    U[Enterprise Users / IdP] --> G[Policy & API Gateway<br/>Auth · RBAC · Guardrails · Cache]
    G --> R[RAG Pipeline<br/>Hybrid Search · RBAC Filter · Reranker]
    G --> M[Model Layer<br/>mlx-llm-finetune-lab / Hosted Fallback]
    R --> Q[(Qdrant Dense + BM25 Index)]
    G --> O[Evaluation & Ops<br/>Ragas · Latency · Tokens · Cost]
```

## Architect Readiness Scorecard (0 / 6)
- [ ] Hybrid RAG, reranking, and retrieval evaluation
- [ ] LoRA/QLoRA fine-tuning with a reproducible dataset (`mlx-llm-finetune-lab`)
- [ ] Held-out baseline vs. adapted model comparison (`mlx-llm-finetune-lab`)
- [ ] Retrieval-time document authorization preventing unauthorized access
- [ ] Latency, quality, token usage, and cost per request telemetry
- [ ] Architecture diagrams, threat model, deployment plan, and rollback strategy
