"""``POST /api/login``: exchange a name and password for a short-lived token."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import get_settings
from app.security import counters
from app.security.jwt_auth import ACCESS_TOKEN_EXPIRE_MINUTES, create_access_token
from app.security.users import authenticate

router = APIRouter(tags=["auth"])

#: Guesses against one account from many addresses, as a multiple of the per-address limit.
_ACCOUNT_LIMIT_FACTOR = 10


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"  # nosec B105 - OAuth token type, not a password
    expires_in: int
    username: str
    role: str


@router.post("/api/login", response_model=LoginResponse)
async def login(body: LoginRequest, request: Request) -> LoginResponse:
    settings = get_settings()
    address = request.client.host if request.client else "unknown"
    from_address, on_account = f"login:{body.username}|{address}", f"login:{body.username}"
    limit, window = settings.max_password_attempts, settings.lockout_s
    if (
        await counters.register_attempt(from_address, window) > limit
        or await counters.register_attempt(on_account, window) > limit * _ACCOUNT_LIMIT_FACTOR
    ):
        raise HTTPException(
            429, "Too many failed logins. Try again later.", {"Retry-After": str(window)}
        )
    user = await asyncio.to_thread(authenticate, body.username, body.password)
    if user is None:
        raise HTTPException(401, "Wrong user name or password")
    await counters.clear_attempts(from_address)
    await counters.clear_attempts(on_account)
    return LoginResponse(
        access_token=create_access_token(user.name, user.role, user.tenant),
        expires_in=ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        username=user.name,
        role=user.role,
    )
