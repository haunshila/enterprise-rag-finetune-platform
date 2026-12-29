from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

JWT_SECRET = os.getenv("JWT_SECRET", "dev-local-secret-change-in-prod-32bytes")
JWT_ALGORITHM = "HS256"
security = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str
    roles: list[str]


def create_dev_token(user_id: str, roles: list[str], ttl_seconds: int = 3600) -> str:
    """Issue a signed JWT for local sprint testing and integration checks."""
    now = int(time.time())
    payload = {
        "sub": user_id,
        "roles": roles,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> AuthenticatedUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer JWT token.",
        )

    try:
        payload = jwt.decode(
            credentials.credentials,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid JWT token: {exc}",
        ) from exc

    user_id = str(payload.get("sub", "")).strip()
    roles = payload.get("roles", [])
    if not user_id or not isinstance(roles, list) or not roles:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token missing valid 'sub' or 'roles' claims.",
        )
    return AuthenticatedUser(user_id=user_id, roles=[str(r) for r in roles])
