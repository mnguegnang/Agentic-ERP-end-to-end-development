"""Login, roles and token secret (evaluation 2026-12-23, K8)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from app.agents import orchestrator
from app.api import routes_login
from app.api.schemas import VALID_INTENTS, IntentClassification
from app.security import users
from app.security.jwt_auth import DEFAULT_SECRET, check_secret, decode_access_token
from app.security.principal import Principal, acting_as
from app.security.rbac import is_allowed
from fastapi import FastAPI
from starlette.testclient import TestClient


def _classified(intent: str) -> AsyncMock:
    result = IntentClassification(
        intent=intent, intent_confidence=0.95, ddd_context="logistics", reasoning="t"
    )
    return AsyncMock(return_value=result)


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["viewer", "made-up"])
async def test_role_without_the_right_never_reaches_a_solver(role: str) -> None:
    extract = AsyncMock(side_effect=AssertionError("solver path entered"))
    with (
        patch.object(orchestrator, "llm_classify_intent", new=_classified("mcnf_solve")),
        patch.object(orchestrator, "_extract_mcnf_params", new=extract),
        acting_as(Principal("v", role)),
    ):
        response = await orchestrator.run_orchestrator("route 5 units")
    extract.assert_not_awaited()
    assert response.error == "forbidden"
    assert response.solver_result is None


@pytest.mark.parametrize("intent", sorted(VALID_INTENTS))
def test_permission_table(intent: str) -> None:
    reads = {"kg_query", "contract_query", "out_of_scope_or_help"}
    assert is_allowed("viewer", intent) is (intent in reads)
    assert is_allowed("analyst", intent) and is_allowed("manager", intent)
    assert is_allowed("admin", intent)
    assert not is_allowed("", intent)


@pytest.mark.parametrize("secret", ["", DEFAULT_SECRET, "short"])
def test_forgeable_secret_is_refused(secret: str) -> None:
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        check_secret(secret)


def test_application_does_not_start_with_the_default_secret() -> None:
    from app import main

    with (
        patch.object(main, "get_settings", return_value=MagicMock(jwt_secret_key=DEFAULT_SECRET)),
        pytest.raises(RuntimeError, match="JWT_SECRET_KEY"),
        TestClient(main.app),
    ):
        pass


@pytest.fixture
def login() -> TestClient:
    account = {
        "password_hash": users.hash_password("correct horse battery"),
        "role": "analyst",
        "tenant": "acme",
    }
    settings = MagicMock(
        app_users=json.dumps({"alice": account}), max_password_attempts=5, lockout_s=900
    )
    app = FastAPI()
    app.include_router(routes_login.router)
    with (
        patch.object(users, "get_settings", return_value=settings),
        patch.object(routes_login, "get_settings", return_value=settings),
    ):
        yield TestClient(app)


def _login(http: TestClient, name: str, password: str) -> tuple[int, dict]:
    reply = http.post("/api/login", json={"username": name, "password": password})
    return reply.status_code, reply.json()


def test_login_returns_a_token_with_the_accounts_rights(login: TestClient) -> None:
    code, body = _login(login, "alice", "correct horse battery")
    assert code == 200
    claims = decode_access_token(body["access_token"])
    assert Principal.from_claims(claims) == Principal("alice", "analyst", "acme")


def test_wrong_name_and_wrong_password_look_the_same(login: TestClient) -> None:
    assert _login(login, "alice", "nope") == _login(login, "nobody", "nope")
    assert _login(login, "alice", "nope")[0] == 401


def test_login_guessing_is_blocked_and_success_resets_the_count(login: TestClient) -> None:
    assert [_login(login, "alice", "x")[0] for _ in range(4)] == [401] * 4
    assert _login(login, "alice", "correct horse battery")[0] == 200
    assert [_login(login, "alice", "x")[0] for _ in range(6)] == [401] * 5 + [429]
    assert _login(login, "alice", "correct horse battery")[0] == 429


def test_token_without_subject_or_role_identifies_nobody() -> None:
    for claims in ({"role": "admin"}, {"sub": "alice"}):
        with pytest.raises(ValueError, match="subject or role"):
            Principal.from_claims(claims)


@pytest.mark.parametrize("stored", ["", "plain", "md5:00:00", "scrypt:zz:zz"])
def test_malformed_hash_never_matches(stored: str) -> None:
    assert users.verify_password("anything", stored) is False
