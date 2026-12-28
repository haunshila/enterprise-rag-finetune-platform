from __future__ import annotations

from fastapi.testclient import TestClient

from gateway import rag_api
from rag.retriever import RetrievalResult, RetrievedChunk


class _FakeRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result

    def retrieve(self, **kwargs):
        return self._result


class _FakeLLM:
    def __init__(self, content: str) -> None:
        self._content = content
        self.called = False

    def generate(self, **kwargs) -> dict:
        self.called = True
        return {
            "content": self._content,
            "prompt_tokens": 120,
            "completion_tokens": 25,
            "latency_ms": 180.5,
        }


def test_query_returns_inline_citations_and_metrics() -> None:
    chunk = RetrievedChunk(
        chunk_id="owasp_llm01:c0",
        doc_id="owasp_llm01",
        section="Prompt Injection",
        text="Validate untrusted inputs before invoking tools.",
        allowed_roles=["security"],
        source_url="https://example.com/llm01",
        stage1_score=0.9,
        rerank_score=0.88,
    )
    fake_res = RetrievalResult(
        query="How to mitigate prompt injection?",
        roles=["security"],
        mode="hybrid_rerank",
        chunks=[chunk],
        retrieval_ms=14.2,
        rerank_ms=42.1,
    )
    fake_llm = _FakeLLM("Validate untrusted inputs first [owasp_llm01:c0].")

    rag_api.retriever = _FakeRetriever(fake_res)  # type: ignore[assignment]
    rag_api.llm_client = fake_llm  # type: ignore[assignment]

    client = TestClient(rag_api.app)
    resp = client.post(
        "/query",
        json={"query": "How to mitigate prompt injection?", "roles": ["security"]},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert fake_llm.called is True
    assert body["fallback_triggered"] is False
    assert body["cited_ids"] == ["owasp_llm01:c0"]
    assert body["prompt_tokens"] == 120


def test_query_triggers_fallback_below_min_rerank_score() -> None:
    weak_chunk = RetrievedChunk(
        chunk_id="pub_fastapi_overview:c0",
        doc_id="pub_fastapi_overview",
        section="Overview",
        text="FastAPI is a modern web framework.",
        allowed_roles=["public"],
        source_url="https://example.com/fastapi",
        stage1_score=0.2,
        rerank_score=0.12,
    )
    fake_res = RetrievalResult(
        query="What is the company vacation policy?",
        roles=["public"],
        mode="hybrid_rerank",
        chunks=[weak_chunk],
        retrieval_ms=12.0,
        rerank_ms=35.0,
    )
    fake_llm = _FakeLLM("Should not be called.")

    rag_api.retriever = _FakeRetriever(fake_res)  # type: ignore[assignment]
    rag_api.llm_client = fake_llm  # type: ignore[assignment]

    client = TestClient(rag_api.app)
    resp = client.post(
        "/query",
        json={"query": "What is the company vacation policy?", "roles": ["public"]},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert fake_llm.called is False
    assert body["fallback_triggered"] is True
    assert body["llm_ms"] == 0.0
    assert "Insufficient evidence" in body["answer"]
