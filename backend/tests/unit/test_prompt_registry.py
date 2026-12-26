"""Prompt Registry (MLflow blueprint WP7, criterion A7). Real temp MLflow store."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

mlflow = pytest.importorskip("mlflow")

from app import prompts  # noqa: E402
from app.observability import mlflow_setup  # noqa: E402
from scripts import register_prompts  # noqa: E402

pytestmark = pytest.mark.mlflow

_SAMPLE = {"menu": "SUPPLIED_BY, PROVIDES", "document": "DOC {x}", "chunk": "CHUNK"}


def _vars(spec: prompts.PromptSpec) -> dict[str, str]:
    return {v: _SAMPLE[v] for v in spec.variables}


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # SQLite stores default the artifact root to ./mlruns in the CWD.
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    mlflow.set_tracking_uri(uri)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setitem(mlflow_setup._state, "configured", True)
    prompts.reset()
    try:
        yield uri
    finally:
        prompts.reset()
        mlflow.set_tracking_uri(previous)


def test_catalog_has_15_unique_prompts_with_declared_variables() -> None:
    assert len(prompts.CATALOG) == 15
    assert len({s.name for s in prompts.CATALOG}) == 15
    for spec in prompts.CATALOG:
        text = prompts.code_template(spec)
        assert set(re.findall(r"\{(\w+)\}", text)) == set(spec.variables), spec.name


def test_registry_templates_leave_no_braces_after_formatting() -> None:
    for spec in prompts.CATALOG:
        template = prompts.registry_template(spec)
        rendered = prompts.render_registry(template, _vars(spec))
        assert "{{" not in rendered and "}}" not in rendered, spec.name


def test_a7_version_1_is_byte_identical_to_code(store: str) -> None:
    register_prompts.register_all(promote=False, git_sha="test")
    for spec in prompts.CATALOG:
        v1 = mlflow.genai.load_prompt(f"prompts:/{spec.name}/1")
        expected = prompts.code_template(spec)
        if spec.variables:
            expected = expected.format(**_vars(spec))
        assert prompts.render_registry(v1.template, _vars(spec)) == expected, spec.name


def test_register_is_idempotent_and_alias_moves_only_on_promote(store: str) -> None:
    first = register_prompts.register_all(promote=False, git_sha="a")
    assert all(row["version"] == 1 and row["created"] for row in first)
    again = register_prompts.register_all(promote=False, git_sha="a")
    assert not any(row["created"] for row in again)
    name = prompts.CATALOG[0].name
    assert mlflow.genai.load_prompt(f"prompts:/{name}@production", allow_missing=True) is None

    register_prompts.register_all(promote=True, git_sha="a")
    assert mlflow.genai.load_prompt(f"prompts:/{name}@production").version == 1


def test_get_prompt_serves_production_alias_and_records_version(store: str) -> None:
    spec = prompts.by_name("erp.synthesis.system")
    register_prompts.register_all(promote=False, git_sha="a")
    mlflow.genai.register_prompt(spec.name, "EDITED SYNTH PROMPT")
    mlflow.genai.set_prompt_alias(spec.name, "production", 2)

    versions = prompts.refresh_all()
    assert versions[spec.name] == 2
    assert prompts.get_prompt(spec.name) == "EDITED SYNTH PROMPT"
    assert prompts.resolved_versions()[spec.name] == 2


def test_relation_prompt_variables_render_from_registry(store: str) -> None:
    register_prompts.register_all(promote=True, git_sha="a")
    prompts.refresh_all()
    out = prompts.get_prompt("erp.kg.relation.system", menu="X_REL")
    assert "X_REL" in out and "{menu}" not in out


def test_missing_alias_falls_back_to_code(store: str) -> None:
    register_prompts.register_all(promote=False, git_sha="a")  # no production alias
    prompts.refresh_all()
    spec = prompts.by_name("erp.intent.system")
    assert prompts.get_prompt(spec.name) == prompts.code_template(spec)


def test_registry_error_falls_back_to_code(store: str) -> None:
    with patch("mlflow.genai.load_prompt", side_effect=RuntimeError("registry down")):
        prompts.refresh_all()
    spec = prompts.by_name("erp.crag.rewrite.system")
    assert prompts.get_prompt(spec.name) == prompts.code_template(spec)


def test_code_source_never_touches_registry(store: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prompts, "_source", lambda: "code")
    with patch("mlflow.genai.load_prompt") as load:
        assert prompts.refresh_all() == {}
        spec = prompts.by_name("erp.kg.entity.system")
        assert prompts.get_prompt(spec.name) == prompts.code_template(spec)
    load.assert_not_called()


def test_disabled_mlflow_serves_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(mlflow_setup._state, "configured", False)
    prompts.reset()
    out = prompts.get_prompt("erp.contextualize.user", document="D", chunk="C")
    assert out == prompts.code_template(prompts.by_name("erp.contextualize.user")).format(
        document="D", chunk="C"
    )


def test_get_prompt_never_blocks_on_the_registry(store: str) -> None:
    calls: list[Any] = []

    def _slow(*args: Any, **kwargs: Any) -> None:
        calls.append(args)
        raise RuntimeError("would block")

    with (
        patch.object(prompts, "_schedule_refresh") as schedule,
        patch("mlflow.genai.load_prompt", side_effect=_slow),
    ):
        prompts.get_prompt("erp.intent.system")
    assert calls == []  # the request path itself never calls the registry
    schedule.assert_called_once()


def test_use_sites_route_through_get_prompt() -> None:
    backend = Path(__file__).resolve().parents[2] / "app"
    used = "\n".join(
        (backend / f).read_text()
        for f in (
            "agents/orchestrator.py",
            "agents/kg_agent.py",
            "rag/evaluator.py",
            "rag/contextualizer.py",
        )
    )
    for spec in prompts.CATALOG:
        assert f'"{spec.name}"' in used, f"{spec.name} not loaded via get_prompt"
    # ...and no call site reads a constant directly any more.
    direct = [
        "_PARAM_EXTRACT_INSTRUCTIONS[",
        "SystemMessage(_INTENT_SYSTEM)",
        "SystemMessage(_SYNTH_SYSTEM)",
        "SolveMcnfInput, _MCNF_INSTRUCTIONS",
        "SystemMessage(_ENTITY_SYSTEM)",
        "_RELATION_SYSTEM.format(",
        "SystemMessage(_BATCH_EVAL_SYSTEM_PROMPT)",
        "SystemMessage(_REWRITE_SYSTEM_PROMPT)",
        "SystemMessage(_SYSTEM)",
        "_PROMPT.format(",
    ]
    for pattern in direct:
        assert pattern not in used, f"direct use of a prompt constant: {pattern}"
