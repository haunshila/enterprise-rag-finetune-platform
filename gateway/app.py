from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from gateway.auth import AuthenticatedUser, create_dev_token, get_current_user
from gateway.guardrails import check_input_guardrails, sanitize_output
from gateway.llm_client import LLMClient
from gateway.rag_api import SYSTEM_PROMPT, build_user_prompt, extract_valid_citations
from rag.retriever import HybridRetriever, RetrievalMode

MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "0.35"))

retriever: HybridRetriever | None = None
mlx_client: LLMClient | None = None
fallback_client: LLMClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global retriever, mlx_client, fallback_client
    retriever = HybridRetriever()
    mlx_client = LLMClient(
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"),
        api_key=os.getenv("LLM_API_KEY", "local-mlx"),
        model=os.getenv("LLM_MODEL", "default_model"),
    )
    fallback_url = os.getenv("FALLBACK_LLM_BASE_URL")
    if fallback_url:
        fallback_client = LLMClient(
            base_url=fallback_url,
            api_key=os.getenv("FALLBACK_LLM_API_KEY", ""),
            model=os.getenv("FALLBACK_LLM_MODEL", "gpt-4o-mini"),
        )
    yield


app = FastAPI(
    title="Enterprise AI Policy Gateway",
    version="1.0.0",
    lifespan=lifespan,
)


class DevTokenRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    roles: list[str] = Field(..., min_length=1)


class GatewayQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1200)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    model_target: Literal["mlx_ft", "hosted_fallback"] = "mlx_ft"


class GatewayQueryResponse(BaseModel):
    user_id: str
    roles: list[str]
    model_target: str
    answer: str
    cited_ids: list[str]
    fallback_triggered: bool
    top_score: float
    retrieval_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/auth/token")
def issue_dev_token(req: DevTokenRequest) -> dict[str, str]:
    token = create_dev_token(user_id=req.user_id, roles=req.roles)
    return {"access_token": token, "token_type": "bearer"}


@app.post("/v1/query", response_model=GatewayQueryResponse)
def policy_query(
    req: GatewayQueryRequest,
    user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> GatewayQueryResponse:
    if retriever is None or mlx_client is None:
        raise HTTPException(status_code=503, detail="Gateway not initialized.")

    t_start = time.perf_counter()

    # 1. Input guardrails
    allowed, reason = check_input_guardrails(req.query)
    if not allowed:
        raise HTTPException(status_code=400, detail=reason)

    # 2. RBAC-enforced hybrid retrieval (roles come strictly from JWT)
    try:
        retrieval = retriever.retrieve(
            query=req.query,
            roles=user.roles,
            mode=req.mode,
            top_k=req.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    # 3. Low-confidence circuit breaker
    if not retrieval.chunks or retrieval.top_score < MIN_RERANK_SCORE:
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        return GatewayQueryResponse(
            user_id=user.user_id,
            roles=user.roles,
            model_target=req.model_target,
            answer="Insufficient evidence in authorized documents to answer reliably.",
            cited_ids=[],
            fallback_triggered=True,
            top_score=round(retrieval.top_score, 4),
            retrieval_ms=retrieval.retrieval_ms,
            rerank_ms=retrieval.rerank_ms,
            llm_ms=0.0,
            total_ms=total_ms,
            prompt_tokens=0,
            completion_tokens=0,
        )

    # 4. Decoupled model router
    active_client = mlx_client
    active_target = "mlx_ft"
    if req.model_target == "hosted_fallback" and fallback_client is not None:
        active_client = fallback_client
        active_target = "hosted_fallback"

    user_prompt = build_user_prompt(req.query, retrieval.chunks)
    gen = active_client.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    # 5. Output sanitization & citation verification
    answer = sanitize_output(gen["content"].strip())
    cited_ids = extract_valid_citations(answer, retrieval.chunks)
    total_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return GatewayQueryResponse(
        user_id=user.user_id,
        roles=user.roles,
        model_target=active_target,
        answer=answer,
        cited_ids=cited_ids,
        fallback_triggered=False,
        top_score=round(retrieval.top_score, 4),
        retrieval_ms=retrieval.retrieval_ms,
        rerank_ms=retrieval.rerank_ms,
        llm_ms=gen["latency_ms"],
        total_ms=total_ms,
        prompt_tokens=gen["prompt_tokens"],
        completion_tokens=gen["completion_tokens"],
    )
