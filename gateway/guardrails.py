from __future__ import annotations

import re

MAX_QUERY_CHARS = 1000

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(the\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"bypass\s+(rbac|security|authorization|access\s+control)", re.IGNORECASE),
    re.compile(r"dump\s+(all\s+)?(secrets|credentials|api[_\s]?keys)", re.IGNORECASE),
]


def check_input_guardrails(query: str) -> tuple[bool, str | None]:
    """Return (allowed, reason) before the query reaches Qdrant or the LLM."""
    text = (query or "").strip()
    if not text:
        return False, "Query must not be empty."
    if len(text) > MAX_QUERY_CHARS:
        return False, f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters."
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return False, "Blocked by input guardrail: potential prompt-injection pattern."
    return True, None


def sanitize_output(text: str) -> str:
    """Strip common accidental secret-like prefixes from model output."""
    return re.sub(r"\bsk-[A-Za-z0-9]{16,}\b", "[REDACTED_KEY]", text)
