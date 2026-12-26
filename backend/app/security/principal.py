"""Who is asking: the authenticated caller of the current request.

The chat route publishes a ``Principal`` in a ContextVar; the orchestrator
copies it into the graph state, where the role check and the approval ledger
read it. Direct in-process calls (evaluation scripts, tests) have no principal:
they are trusted code, not users.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings
from app.security.jwt_auth import decode_access_token

DEFAULT_TENANT = "default"


@dataclass(frozen=True)
class Principal:
    subject: str
    role: str
    tenant: str = DEFAULT_TENANT

    @property
    def key(self) -> str:
        """Identity used for limits and ledgers; NUL cannot occur in a claim we issue."""
        return f"{self.tenant}\x00{self.subject}"

    @classmethod
    def from_claims(cls, claims: Mapping[str, Any]) -> Principal:
        """A token without a subject or role is refused: it identifies nobody."""
        subject, role = claims.get("sub"), claims.get("role")
        if not subject or not role:
            raise ValueError("token has no subject or role")
        return cls(str(subject), str(role), str(claims.get("tenant") or DEFAULT_TENANT))


#: Used only when ``auth.require_login`` is false: may read, may not run a solver.
ANONYMOUS = Principal("anonymous", "viewer", "public")

_CURRENT: ContextVar[Principal | None] = ContextVar("erp_principal", default=None)


def current() -> Principal | None:
    return _CURRENT.get()


@contextmanager
def acting_as(principal: Principal | None) -> Iterator[None]:
    token = _CURRENT.set(principal)
    try:
        yield
    finally:
        _CURRENT.reset(token)


_bearer = HTTPBearer(auto_error=False)


def require_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Principal:
    """FastAPI dependency: the caller named by the ``Authorization: Bearer`` token."""
    if credentials is None:
        if not get_settings().require_login:
            return ANONYMOUS
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Login required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return Principal.from_claims(decode_access_token(credentials.credentials))
    except ValueError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid token") from exc
