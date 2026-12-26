"""Shared fixtures for every test suite.

``JWT_SECRET_KEY`` is set before any test imports the settings: the application
refuses to start with the default secret from ``.env.example``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest

os.environ["JWT_SECRET_KEY"] = "test-only-secret-" + "0" * 48


@pytest.fixture(autouse=True)
def _in_memory_counters() -> Iterator[None]:
    """Password attempts and spend totals: per test, never a developer's Redis."""
    from app.security import counters

    down = MagicMock(side_effect=ConnectionError("no Redis in tests"))
    counters.reset_local()
    with patch.object(counters, "_get_redis", new=down):
        yield
    counters.reset_local()


@pytest.fixture
def analyst_chat() -> str:
    """WebSocket path of a logged-in analyst."""
    from app.security.jwt_auth import create_access_token

    return f"/ws/chat?token={create_access_token('tester', 'analyst')}"
