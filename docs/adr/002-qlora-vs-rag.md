# ADR-002: Decoupled RAG for Facts, MLX QLoRA for Structured Output

- **Status:** Accepted
- **Date:** 2026-12-29

## Context
The unmodified `Qwen3-4B-4bit` base model produced 51.7% JSON validity, 28.3% exact citation accuracy, and 0.0% abstention accuracy on held-out `test.jsonl`, averaging 224.7 completion tokens (~9.1s P50).

## Decision
Keep dynamic enterprise knowledge exclusively in Qdrant RAG and apply 4-bit MLX QLoRA (`rank=16`, `scale=32.0`, `num_layers=8`, `mask_prompt=true`, `grad_checkpoint=true`) solely to enforce strict `{answer, citations, confidence}` JSON output and abstention discipline. Serve base weights and `adapters/v1` decoupled via `mlx_lm.server` rather than fusing into 4-bit weights.

## Trade-offs & Consequences
- **Pros:** Held-out `test.jsonl` reached 100.0% JSON validity, 100.0% citation accuracy, and 100.0% abstention accuracy; completion tokens dropped 81.5% (41.6 avg) and P50 latency dropped 79.9% (1.83s). Independent adapter rollbacks require zero re-indexing.
- **Cons:** Training loss hit `0.000` on a 600-row, 18-template synthetic dataset; production generalization requires expanding to diverse, unseen documents and paraphrased queries.
