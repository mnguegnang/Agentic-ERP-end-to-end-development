"""GEPA prompt optimisation guards (MLflow blueprint WP15). No LLM, real temp store."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from app import prompts  # noqa: E402
from app.evals import mlflow_eval  # noqa: E402
from scripts import optimize_prompt, register_prompts  # noqa: E402

pytestmark = pytest.mark.mlflow


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("gepa").experiment_id
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def _dataset(name: str, role: str, queries: list[str]) -> None:
    mlflow_eval.sync_dataset(
        name.rsplit("-v", 1)[0] if "-v" in name else name,
        [{"inputs": {"query": q}, "expectations": {"x": 1}} for q in queries],
        role=role,
        source_file="t",
        source_sha256=name,
        git_sha="a",
    )


def _train(queries: list[str]) -> None:
    ds = mlflow.genai.datasets.create_dataset(name="erp-prompt-train", tags={"role": "train"})
    ds.merge_records([{"inputs": {"query": q}, "expectations": {"x": 1}} for q in queries])


def test_promotion_rule() -> None:
    base = {"pass_hat_1": 0.80, "numeric_grounding/mean": 0.90, "other_metric": 5.0}
    ok, _ = optimize_prompt.promotion_allowed(
        {"pass_hat_1": 0.80, "numeric_grounding/mean": 0.95, "other_metric": 1.0}, base
    )
    assert ok
    ok, why = optimize_prompt.promotion_allowed(
        {"pass_hat_1": 0.82, "numeric_grounding/mean": 0.85}, base
    )
    assert not ok and "numeric_grounding/mean" in why[0]
    ok, _ = optimize_prompt.promotion_allowed(
        {"pass_hat_1": 0.79, "numeric_grounding/mean": 1.0}, base
    )
    assert not ok
    ok, _ = optimize_prompt.promotion_allowed({"pass_hat_1": 0.9}, base)
    assert not ok  # a scorer missing from the candidate is not "no regression"


def test_train_set_must_be_role_train_and_disjoint(store: str) -> None:
    with pytest.raises(SystemExit, match="role=train"):
        optimize_prompt.check_train_dataset()
    _train(["Route 50 units A to C", "Penalty for late delivery?"])
    assert optimize_prompt.check_train_dataset().name == "erp-prompt-train"
    _dataset("erp-reliability", "eval", ["penalty for late  delivery?"])
    with pytest.raises(SystemExit, match="overlap"):
        optimize_prompt.check_train_dataset()


def test_live_target_reads_the_patched_template(store: str) -> None:
    register_prompts.register_all(promote=True, git_sha="a")
    uri = f"prompts:/{optimize_prompt.TARGET}/1"
    from app.agents import orchestrator
    from mlflow.entities.model_registry import PromptVersion

    with optimize_prompt.live_target(uri):
        assert orchestrator.get_prompt(optimize_prompt.TARGET) == prompts.code_template(
            prompts.by_name(optimize_prompt.TARGET)
        )
        # What GEPA does: patch PromptVersion.template to a candidate.
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(PromptVersion, "template", property(lambda self: "CANDIDATE PROMPT"))
            assert orchestrator.get_prompt(optimize_prompt.TARGET) == "CANDIDATE PROMPT"
        assert orchestrator.get_prompt("erp.intent.system") != "CANDIDATE PROMPT"
    assert orchestrator.get_prompt is prompts.get_prompt


def test_decide_moves_alias_only_when_allowed(store: str) -> None:
    register_prompts.register_all(promote=True, git_sha="a")
    mlflow.genai.register_prompt(optimize_prompt.TARGET, "CANDIDATE")

    def _parent(p1: float, grounding: float) -> str:
        with mlflow.start_run() as parent:
            mlflow.log_metric("pass_hat_1", p1)
            with mlflow.start_run(nested=True):
                mlflow.set_tag("trial", "1")
                mlflow.log_metric("numeric_grounding/mean", grounding)
        return parent.info.run_id

    base = _parent(0.8, 0.9)
    worse = _parent(0.85, 0.7)
    better = _parent(0.85, 0.95)
    assert optimize_prompt.decide(2, worse, base) == 1
    alias = mlflow.genai.load_prompt(f"prompts:/{optimize_prompt.TARGET}@production")
    assert alias.version == 1
    assert optimize_prompt.decide(2, better, base) == 0
    alias = mlflow.genai.load_prompt(f"prompts:/{optimize_prompt.TARGET}@production")
    assert alias.version == 2


def test_train_set_with_wrong_role_is_refused(store: str) -> None:
    ds = mlflow.genai.datasets.create_dataset(name="erp-prompt-train", tags={"role": "eval"})
    ds.merge_records([{"inputs": {"query": "q"}, "expectations": {"x": 1}}])
    with pytest.raises(SystemExit, match="role=train"):
        optimize_prompt.check_train_dataset()
