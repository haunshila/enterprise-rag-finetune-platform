from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Literal

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "enterprise_docs")

DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    allowed_roles: list[str]
    source_url: str
    stage1_score: float
    rerank_logit: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    roles: list[str]
    mode: RetrievalMode
    chunks: list[RetrievedChunk] = field(default_factory=list)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0

    @property
    def top_score(self) -> float:
        if not self.chunks:
            return 0.0
        first = self.chunks[0]
        return first.rerank_score if first.rerank_score is not None else first.stage1_score


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def normalize_roles(roles: list[str]) -> list[str]:
    """Fail-closed role normalization: reject missing or empty role claims."""
    cleaned = sorted({r.strip().lower() for r in roles if r and r.strip()})
    if not cleaned:
        raise ValueError("At least one valid RBAC role is required for retrieval.")
    return cleaned


def build_rbac_filter(roles: list[str]) -> models.Filter:
    """Build mandatory Qdrant pre-filter restricting points to caller's roles."""
    cleaned = normalize_roles(roles)
    return models.Filter(
        must=[
            models.FieldCondition(
                key="allowed_roles",
                match=models.MatchAny(any=cleaned),
            )
        ]
    )


class HybridRetriever:
    """Two-stage RBAC-enforced retriever: Qdrant Dense+BM25 (RRF) -> Cross-Encoder."""

    def __init__(
        self,
        qdrant_url: str = QDRANT_URL,
        collection_name: str = COLLECTION_NAME,
        client: QdrantClient | None = None,
        dense_model: TextEmbedding | None = None,
        sparse_model: SparseTextEmbedding | None = None,
        reranker: CrossEncoder | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.client = client or QdrantClient(url=qdrant_url)
        self._dense_model = dense_model
        self._sparse_model = sparse_model
        self._reranker = reranker

    @property
    def dense_model(self) -> TextEmbedding:
        if self._dense_model is None:
            self._dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
        return self._dense_model

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            self._sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
        return self._sparse_model

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(RERANKER_MODEL_NAME)
        return self._reranker

    def retrieve(
        self,
        query: str,
        roles: list[str],
        mode: RetrievalMode = "hybrid_rerank",
        stage1_limit: int = 30,
        top_k: int = 5,
    ) -> RetrievalResult:
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        cleaned_roles = normalize_roles(roles)
        rbac_filter = build_rbac_filter(cleaned_roles)

        # --- Stage 1: Qdrant pre-filtered retrieval ---
        t0 = time.perf_counter()
        dense_vec = next(iter(self.dense_model.embed([query]))).tolist()

        if mode == "dense":
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using="dense",
                query_filter=rbac_filter,
                limit=top_k,
                with_payload=True,
            )
        else:
            sparse_emb = next(iter(self.sparse_model.embed([query])))
            sparse_vec = models.SparseVector(
                indices=sparse_emb.indices.tolist(),
                values=sparse_emb.values.tolist(),
            )
            fetch_limit = stage1_limit if mode == "hybrid_rerank" else top_k
            response = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vec,
                        using="dense",
                        filter=rbac_filter,
                        limit=stage1_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vec,
                        using="bm25",
                        filter=rbac_filter,
                        limit=stage1_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=rbac_filter,
                limit=fetch_limit,
                with_payload=True,
            )
        retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Defense-in-depth verification on returned payloads
        role_set = set(cleaned_roles)
        candidates: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            doc_roles = [r.lower() for r in payload.get("allowed_roles", [])]
            if not (role_set & set(doc_roles)):
                raise PermissionError(
                    f"RBAC violation: chunk {payload.get('chunk_id')} leaked to roles {cleaned_roles}."
                )
            candidates.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    doc_id=str(payload.get("doc_id", "")),
                    section=str(payload.get("section", "")),
                    text=str(payload.get("text", "")),
                    allowed_roles=doc_roles,
                    source_url=str(payload.get("source_url", "")),
                    stage1_score=float(point.score),
                )
            )

        # --- Stage 2: Local Cross-Encoder Reranking ---
        rerank_ms = 0.0
        if mode == "hybrid_rerank" and candidates:
            t1 = time.perf_counter()
            pairs = [(query, c.text) for c in candidates]
            raw_logits = self.reranker.predict(pairs)
            reranked: list[RetrievedChunk] = []
            for chunk, logit in zip(candidates, raw_logits, strict=True):
                logit_val = float(logit)
                reranked.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        doc_id=chunk.doc_id,
                        section=chunk.section,
                        text=chunk.text,
                        allowed_roles=chunk.allowed_roles,
                        source_url=chunk.source_url,
                        stage1_score=chunk.stage1_score,
                        rerank_logit=round(logit_val, 4),
                        rerank_score=round(sigmoid(logit_val), 4),
                    )
                )
            reranked.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            candidates = reranked[:top_k]
            rerank_ms = round((time.perf_counter() - t1) * 1000, 2)
        else:
            candidates = candidates[:top_k]

        return RetrievalResult(
            query=query,
            roles=cleaned_roles,
            mode=mode,
            chunks=candidates,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
        )


if __name__ == "__main__":
    retriever = HybridRetriever()
    demo_query = "How do we mitigate LLM09 vector and embedding weaknesses?"

    for role in ("public", "security"):
        res = retriever.retrieve(query=demo_query, roles=[role], mode="hybrid_rerank", top_k=3)
        print(
            f"\nRole={role!r} | retrieval={res.retrieval_ms}ms | "
            f"rerank={res.rerank_ms}ms | hits={len(res.chunks)}"
        )
        for chunk in res.chunks:
            print(
                f"  - {chunk.chunk_id} (score={chunk.rerank_score}, "
                f"roles={chunk.allowed_roles}) :: {chunk.section}"
            )
