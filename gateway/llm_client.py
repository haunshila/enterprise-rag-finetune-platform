from __future__ import annotations

import os
import time

from openai import OpenAI


class LLMClient:
    """OpenAI-compatible client decoupled from the underlying inference backend."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "local-mlx")
        self.model = model or os.getenv("LLM_MODEL", "default_model")
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> dict:
        start = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 1)
        usage = resp.usage
        return {
            "content": resp.choices[0].message.content or "",
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "latency_ms": latency_ms,
        }
