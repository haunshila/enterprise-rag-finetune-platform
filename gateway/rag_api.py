from __future__ import annotations

import os
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway.llm_client import LLMClient
from rag.retriever import HybridRetriever, RetrievalMode, RetrievedChunk

MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.35"))
CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9_:-]+)\]")

SYSTEM_PROMPT = (
    "You are a precise enterprise technical assistant. "
    "Answer the question strictly using the provided context chunks. "
    "Every factual claim MUST include an inline citation in the exact format "
    "[doc_id:chunk_id]. If the context does not contain enough information to "
    "answer, reply with: 'Insufficient evidence in the provided context.'"
)

retriever: HybridRetriever | None = None
llm_client: LLMClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global retriever, llm_client
    retriever = HybridRetriever()
    llm_client = LLMClient()
    yield


app = FastAPI(
    title="Enterprise RAG API",
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    roles: list[str] = Field(default_factory=lambda: ["public"], min_length=1)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    score: float
    source_url: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    cited_ids: list[str]
    fallback_triggered: bool
    top_score: float
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    prompt_tokens: int
    completion_tokens: int


def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    context_blocks = [
        f"[{c.chunk_id}] (Section: {c.section})\n{c.text}" for c in chunks
    ]
    context_str = "\n\n---\n\n".join(context_blocks)
    return f"Context:\n{context_str}\n\nQuestion: {query}"


def extract_valid_citations(answer: str, chunks: list[RetrievedChunk]) -> list[str]:
    valid_ids = {c.chunk_id for c in chunks}
    found = CITATION_PATTERN.findall(answer)
    return sorted({cid for cid in found if cid in valid_ids})


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest) -> QueryResponse:
    if retriever is None or llm_client is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        retrieval = retriever.retrieve(
            query=req.query,
            roles=req.roles,
            mode=req.mode,
            top_k=req.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    citations = [
        Citation(
            chunk_id=c.chunk_id,
            doc_id=c.doc_id,
            section=c.section,
            score=round(c.rerank_score if c.rerank_score is not None else c.stage1_score, 4),
            source_url=c.source_url,
        )
        for c in retrieval.chunks
    ]

    # Circuit breaker: avoid LLM hallucination on weak retrieval hits
    if not retrieval.chunks or retrieval.top_score < MIN_RERANK_SCORE:
        return QueryResponse(
            answer=(
                "Insufficient evidence in authorized documents to answer this "
                "question reliably."
            ),
            citations=citations,
            cited_ids=[],
            fallback_triggered=True,
            top_score=round(retrieval.top_score, 4),
            retrieval_ms=retrieval.retrieval_ms,
            rerank_ms=retrieval.rerank_ms,
            llm_ms=0.0,
            prompt_tokens=0,
            completion_tokens=0,
        )

    user_prompt = build_user_prompt(req.query, retrieval.chunks)
    gen = llm_client.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    answer = gen["content"].strip()
    cited_ids = extract_valid_citations(answer, retrieval.chunks)

    return QueryResponse(
        answer=answer,
        citations=citations,
        cited_ids=cited_ids,
        fallback_triggered=False,
        top_score=round(retrieval.top_score, 4),
        retrieval_ms=retrieval.retrieval_ms,
        rerank_ms=retrieval.rerank_ms,
        llm_ms=gen["latency_ms"],
        prompt_tokens=gen["prompt_tokens"],
        completion_tokens=gen["completion_tokens"],
    )
