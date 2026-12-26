"""Named accounts, read from the ``APP_USERS`` secret (JSON in ``.env``).

    APP_USERS='{"alice": {"password_hash": "scrypt:...", "role": "analyst"}}'

Create an entry (the password is asked for, never passed as an argument):

    cd backend && python -m app.security.users alice analyst [tenant]
"""

from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import os
import sys
from dataclasses import dataclass

from app.config import get_settings
from app.security.principal import DEFAULT_TENANT
from app.security.rbac import Role

# scrypt cost: 16 MiB and roughly 50 ms per check.
_N, _R, _P, _LEN = 2**14, 8, 1, 32


@dataclass(frozen=True)
class User:
    name: str
    password_hash: str
    role: Role
    tenant: str


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=_LEN)


def hash_password(password: str) -> str:
    """``scrypt:<salt>:<hash>``; no ``$``, which Docker Compose would expand."""
    salt = os.urandom(16)
    return f"scrypt:{salt.hex()}:{_scrypt(password, salt).hex()}"


#: Checked when the user does not exist, so both cases take the same time.
_DUMMY_HASH = f"scrypt:{'00' * 16}:{'00' * _LEN}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt, digest = stored.split(":")
        if scheme != "scrypt":
            return False
        return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt)), bytes.fromhex(digest))
    except ValueError:
        return False


def load_users() -> dict[str, User]:
    """Accounts by name. A malformed setting raises: it must not mean "no users"."""
    raw = get_settings().app_users.strip()
    if not raw:
        return {}
    return {
        name: User(
            name=name,
            password_hash=str(entry["password_hash"]),
            role=Role(entry["role"]),
            tenant=str(entry.get("tenant") or DEFAULT_TENANT),
        )
        for name, entry in json.loads(raw).items()
    }


def authenticate(name: str, password: str) -> User | None:
    user = load_users().get(name)
    ok = verify_password(password, user.password_hash if user else _DUMMY_HASH)
    return user if ok else None


def _main(argv: list[str]) -> int:
    if len(argv) not in (2, 3) or argv[1] not in {r.value for r in Role}:
        print(f"usage: python -m app.security.users NAME {'|'.join(Role)} [TENANT]")
        return 2
    password = getpass.getpass("Password (at least 12 characters): ")
    if len(password) < 12 or password != getpass.getpass("Repeat: "):
        print("Too short, or the two entries differ.")
        return 1
    entry = {"password_hash": hash_password(password), "role": argv[1]}
    if len(argv) == 3:
        entry["tenant"] = argv[2]
    print("Add this entry to the JSON object in APP_USERS (.env):")
    print(json.dumps({argv[0]: entry}))
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
