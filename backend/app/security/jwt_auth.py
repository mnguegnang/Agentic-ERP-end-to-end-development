"""JWT authentication (Blueprint §2.4).

Stage 4 implementation.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
from fastapi import HTTPException, status

from app.config import get_settings

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

#: Published in the public repository, so a token signed with it proves nothing.
DEFAULT_SECRET = "changeme_replace_with_64_char_hex"  # nosec B105 - the value to refuse
_MIN_SECRET_CHARS = 32


def check_secret(secret: str) -> None:
    """Raise when tokens signed with ``secret`` could be forged. Called at start-up."""
    if secret.startswith("changeme") or len(secret) < _MIN_SECRET_CHARS:
        raise RuntimeError(
            "JWT_SECRET_KEY is unset, a published default, or shorter than "
            f"{_MIN_SECRET_CHARS} characters: anyone could forge a login token. Set it in .env "
            'to the output of: python -c "import secrets; print(secrets.token_hex(32))"'
        )


def create_access_token(subject: str, role: str, tenant: str = "default") -> str:
    s = get_settings()
    expire = datetime.now(UTC) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {"sub": subject, "role": role, "tenant": tenant, "exp": expire}
    return jwt.encode(payload, s.jwt_secret_key, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    s = get_settings()
    try:
        return jwt.decode(token, s.jwt_secret_key, algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")
