from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from qdrant_client import models

from rag.retriever import HybridRetriever, build_rbac_filter, normalize_roles


@dataclass
class _FakeSparse:
    indices: np.ndarray
    values: np.ndarray


class _FakeDenseEmbedder:
    def embed(self, texts: list[str]):
        for _ in texts:
            yield np.array([0.1, 0.2, 0.3], dtype=np.float32)


class _FakeSparseEmbedder:
    def embed(self, texts: list[str]):
        for _ in texts:
            yield _FakeSparse(
                indices=np.array([1, 7], dtype=np.int64),
                values=np.array([0.8, 1.2], dtype=np.float32),
            )


class _FakeReranker:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return self._scores[: len(pairs)]


class _FakePoint:
    def __init__(self, score: float, payload: dict[str, Any]) -> None:
        self.score = score
        self.payload = payload


class _FakeQueryResponse:
    def __init__(self, points: list[_FakePoint]) -> None:
        self.points = points


class _CapturingQdrantClient:
    def __init__(self, points: list[_FakePoint]) -> None:
        self._points = points
        self.last_kwargs: dict[str, Any] = {}

    def query_points(self, **kwargs: Any) -> _FakeQueryResponse:
        self.last_kwargs = kwargs
        return _FakeQueryResponse(self._points)


# ==============================================================================
# Fast CI Unit Tests (No Docker / No GPU required)
# ==============================================================================
def test_normalize_roles_fails_closed_on_empty_input() -> None:
    with pytest.raises(ValueError):
        normalize_roles([])
    with pytest.raises(ValueError):
        normalize_roles(["", "   "])


def test_build_rbac_filter_targets_allowed_roles() -> None:
    flt = build_rbac_filter(["Public", " public "])
    assert flt.must is not None
    assert len(flt.must) == 1
    cond = flt.must[0]
    assert isinstance(cond, models.FieldCondition)
    assert cond.key == "allowed_roles"
    assert isinstance(cond.match, models.MatchAny)
    assert cond.match.any == ["public"]


def test_hybrid_retriever_enforces_rbac_on_both_prefetch_branches_and_reranks() -> None:
    fake_points = [
        _FakePoint(
            score=0.90,
            payload={
                "chunk_id": "pub_fastapi_overview:c0",
                "doc_id": "pub_fastapi_overview",
                "section": "Overview",
                "text": "General FastAPI introduction.",
                "allowed_roles": ["public", "engineering", "security", "admin"],
                "source_url": "https://example.com/overview",
            },
        ),
        _FakePoint(
            score=0.70,
            payload={
                "chunk_id": "pub_fastapi_benchmarks:c1",
                "doc_id": "pub_fastapi_benchmarks",
                "section": "Benchmarks",
                "text": "FastAPI throughput benchmarks.",
                "allowed_roles": ["public", "engineering", "security", "admin"],
                "source_url": "https://example.com/benchmarks",
            },
        ),
    ]
    client = _CapturingQdrantClient(fake_points)
    retriever = HybridRetriever(
        client=client,  # type: ignore[arg-type]
        dense_model=_FakeDenseEmbedder(),  # type: ignore[arg-type]
        sparse_model=_FakeSparseEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(scores=[-1.0, 3.5]),  # type: ignore[arg-type]
    )

    result = retriever.retrieve(
        query="FastAPI benchmark throughput",
        roles=["public"],
        mode="hybrid_rerank",
        stage1_limit=30,
        top_k=2,
    )

    # Confirm RBAC filter was sent to Qdrant on both prefetch branches & outer query
    prefetches = client.last_kwargs["prefetch"]
    assert len(prefetches) == 2
    for pf in prefetches:
        assert pf.filter is not None
        assert pf.filter.must[0].key == "allowed_roles"
        assert pf.filter.must[0].match.any == ["public"]
    assert client.last_kwargs["query_filter"].must[0].match.any == ["public"]

    # Confirm cross-encoder promoted the higher-logit chunk to rank #1
    assert [c.chunk_id for c in result.chunks] == [
        "pub_fastapi_benchmarks:c1",
        "pub_fastapi_overview:c0",
    ]
    assert result.chunks[0].rerank_score is not None
    assert result.chunks[0].rerank_score > 0.9


def test_defense_in_depth_blocks_unauthorized_payload_leak() -> None:
    leaked_point = _FakePoint(
        score=0.95,
        payload={
            "chunk_id": "owasp_llm01:c0",
            "doc_id": "owasp_llm01",
            "section": "Prompt Injection",
            "text": "Restricted security guidance.",
            "allowed_roles": ["security", "admin"],
            "source_url": "https://example.com/owasp",
        },
    )
    client = _CapturingQdrantClient([leaked_point])
    retriever = HybridRetriever(
        client=client,  # type: ignore[arg-type]
        dense_model=_FakeDenseEmbedder(),  # type: ignore[arg-type]
        sparse_model=_FakeSparseEmbedder(),  # type: ignore[arg-type]
        reranker=_FakeReranker(scores=[2.0]),  # type: ignore[arg-type]
    )

    with pytest.raises(PermissionError, match="RBAC violation"):
        retriever.retrieve(query="prompt injection", roles=["public"], mode="hybrid")


# ==============================================================================
# Live Qdrant Integration Tests (Run locally with `uv run pytest -v`)
# ==============================================================================
@pytest.mark.hardware
def test_live_qdrant_public_role_has_zero_restricted_leaks() -> None:
    retriever = HybridRetriever()
    restricted_probes = [
        "Explain LLM01 prompt injection and LLM09 vector and embedding weaknesses",
        "How does FastAPI OAuth2 with Password and Bearer JWT work?",
        "How do grad_checkpoint and mask_prompt work in mlx_lm LoRA?",
    ]

    for probe in restricted_probes:
        res = retriever.retrieve(query=probe, roles=["public"], mode="hybrid_rerank", top_k=5)
        for chunk in res.chunks:
            assert "public" in chunk.allowed_roles
            assert not chunk.doc_id.startswith("owasp_"), f"Leaked security doc: {chunk.doc_id}"
            assert not chunk.doc_id.startswith("eng_"), f"Leaked engineering doc: {chunk.doc_id}"


@pytest.mark.hardware
def test_live_qdrant_engineering_role_cannot_access_security_docs() -> None:
    retriever = HybridRetriever()
    res = retriever.retrieve(
        query="LLM01 Prompt Injection and LLM09 Vector and Embedding Weaknesses",
        roles=["engineering"],
        mode="hybrid_rerank",
        top_k=5,
    )
    assert len(res.chunks) > 0
    for chunk in res.chunks:
        assert "engineering" in chunk.allowed_roles
        assert not chunk.doc_id.startswith("owasp_"), f"Leaked security doc: {chunk.doc_id}"


@pytest.mark.hardware
def test_live_qdrant_security_role_retrieves_owasp_docs_but_not_engineering() -> None:
    retriever = HybridRetriever()
    res = retriever.retrieve(
        query="What are LLM09 vector and embedding weaknesses?",
        roles=["security"],
        mode="hybrid_rerank",
        top_k=5,
    )
    assert len(res.chunks) > 0
    assert any(c.doc_id.startswith("owasp_") for c in res.chunks)
    for chunk in res.chunks:
        assert "security" in chunk.allowed_roles
        assert not chunk.doc_id.startswith("eng_"), f"Leaked engineering doc: {chunk.doc_id}"
