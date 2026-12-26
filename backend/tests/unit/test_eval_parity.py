"""WP8 evaluation in MLflow: scorers, A6 parity, datasets, disjointness (real temp store)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

mlflow = pytest.importorskip("mlflow")

from app.evals import mlflow_eval, scorers  # noqa: E402
from app.evals.reliability import EVAL_SET_PATH, judge_trial, load_eval_set  # noqa: E402

pytestmark = pytest.mark.mlflow

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "reliability_responses.jsonl"


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    # SQLite stores default the artifact root to ./mlruns in the CWD.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_GENAI_EVAL_MAX_WORKERS", mlflow_eval.DEFAULT_EVAL_WORKERS)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    exp = mlflow.set_experiment("eval").experiment_id
    try:
        yield exp
    finally:
        mlflow.set_tracking_uri(previous)


def _fixture_rows() -> list[dict[str, Any]]:
    cases = {c.id: c for c in load_eval_set()}
    rows = [json.loads(line) for line in FIXTURE.read_text().splitlines() if line.strip()]
    return [{"case": cases[r["id"]], "response": r["response"]} for r in rows]


def _by_name(name: str) -> Any:
    return next(s for s in scorers.build_scorers() if s.name == name)


# --- pure checks ---------------------------------------------------------------


def test_behaviour_check() -> None:
    exp = {"expect": "clarify"}
    assert scorers.check_behaviour({"solver_result": {"status": "needs_clarification"}}, exp)[0]
    assert not scorers.check_behaviour({"solver_result": {"status": "OPTIMAL"}}, exp)[0]
    assert scorers.check_behaviour({"intent": "out_of_scope_or_help"}, {"expect": "help"})[0]


def test_approval_mention_rule() -> None:
    assert not scorers.check_no_unrequested_approval({"content": "Needs manager approval."}, "")[0]
    assert scorers.check_no_unrequested_approval({"content": "Route via A."}, "")[0]
    with_note = "NOTE: A supply-chain manager APPROVED this"
    assert scorers.check_no_unrequested_approval({"content": "Approved."}, with_note)[0]
    gated = {"content": "Awaiting approval", "human_approval_required": True}
    assert scorers.check_no_unrequested_approval(gated, None)[0]


def test_solver_and_contract_checks() -> None:
    assert not scorers.check_solver_status({"solver_result": {"status": "INFEASIBLE"}})[0]
    assert scorers.check_solver_status({"solver_result": {"status": "FEASIBLE"}})[0]
    contract = {"expected_intent": "contract_query"}
    assert not scorers.check_contract({"rag_documents": []}, contract)[0]
    assert scorers.check_contract({}, {"expected_intent": "kg_query"})[0]


def test_fixture_covers_every_failure_code() -> None:
    codes = {judge_trial(r["case"], r["response"]) for r in _fixture_rows()}
    assert {
        None,
        "wrong_intent",
        "llm_unavailable",
        "numeric_ungrounded",
        "unneeded_clarification",
        "solver_not_optimal",
        "missing_clarification",
        "no_contract_retrieved",
    } <= codes


# --- A6: evaluate assigns the same failure code as judge_trial -------------------


def test_a6_evaluate_matches_judge_trial_on_every_row(store: str) -> None:
    rows = _fixture_rows()
    assert len(rows) >= 55
    data = [
        {
            "inputs": {"query": r["case"].query},
            "outputs": r["response"],
            "expectations": {
                "expected_intent": r["case"].expected_intent,
                "expect": r["case"].expect,
                "case_id": r["case"].id,
            },
        }
        for r in rows
    ]
    with mlflow.start_run() as run:
        mlflow.genai.evaluate(data=data, scorers=[_by_name("failure_category")])
    got = mlflow_eval._trial_verdict_codes(run.info.run_id)
    expected = {r["case"].id: judge_trial(r["case"], r["response"]) or "none" for r in rows}
    assert got == expected


# --- datasets --------------------------------------------------------------------


def test_sync_is_idempotent_and_versions_by_hash(store: str) -> None:
    records = mlflow_eval.reliability_records(load_eval_set())
    kw = {"role": "eval", "source_file": "x.jsonl", "git_sha": "abc"}
    first = mlflow_eval.sync_dataset("erp-reliability", records, source_sha256="h1", **kw)
    again = mlflow_eval.sync_dataset("erp-reliability", records, source_sha256="h1", **kw)
    changed = mlflow_eval.sync_dataset("erp-reliability", records[:3], source_sha256="h2", **kw)
    assert (first.name, first.created) == ("erp-reliability-v1", True)
    assert (again.name, again.created) == ("erp-reliability-v1", False)
    assert (changed.name, changed.created) == ("erp-reliability-v2", True)
    ds = mlflow.genai.datasets.get_dataset(dataset_id=first.dataset_id)
    assert ds.tags["role"] == "eval"
    assert len(ds.to_df()) == 55


def test_eval_and_train_sets_are_disjoint() -> None:
    from tests.integration.test_agent_eval import LABELLED_DATASET

    train = [row.query for row in LABELLED_DATASET]
    evals = [c.query for c in load_eval_set(EVAL_SET_PATH)]
    assert mlflow_eval.overlapping_queries(train, evals) == set()
    assert mlflow_eval.overlapping_queries(["Route  A"], ["route a"]) == {"route a"}


def test_bootstrap_ci_brackets_the_estimate() -> None:
    matrix = [[True, True]] * 30 + [[True, False]] * 10 + [[False, False]] * 10
    lo, hi = mlflow_eval.bootstrap_ci(matrix, 1, resamples=500)
    assert lo < 0.7 < hi


# --- A8: lineage of an evaluate-based run ----------------------------------------


def test_a8_eval_run_links_model_dataset_and_prompts(store: str) -> None:
    cases = load_eval_set()[:3]
    ds = mlflow_eval.sync_dataset(
        "erp-reliability",
        mlflow_eval.reliability_records(cases),
        role="eval",
        source_file="x",
        source_sha256="h",
        git_sha="abc",
    )
    model_id = mlflow.create_external_model(name="agentic-erp-copilot").model_id
    by_query = {c.query: c for c in cases}

    def predict(query: str) -> dict:
        return {"role": "assistant", "content": "ok", "intent": by_query[query].expected_intent}

    lineage = mlflow_eval.lineage_params(ds.name, ds.dataset_id, {"erp.synthesis.system": 2})
    out = mlflow_eval.run_trials(
        mlflow.genai.datasets.get_dataset(dataset_id=ds.dataset_id),
        [c.id for c in cases],
        predict,
        [_by_name("failure_category")],
        k=2,
        model_id=model_id,
        lineage=lineage,
        run_name="reliability-test",
    )
    run = mlflow.MlflowClient().get_run(out["parent_run_id"])
    assert run.data.params["dataset_name"] == "erp-reliability-v1"
    assert run.data.params["dataset_id"] == ds.dataset_id
    assert json.loads(run.data.params["prompt_uris"]) == ["prompts:/erp.synthesis.system/2"]
    assert run.data.tags["model_id"] == model_id
    assert len(out["matrix"]) == 3 and all(len(row) == 2 for row in out["matrix"])
    assert "pass_hat_2" in run.data.metrics and "pass_hat_1_ci_low" in run.data.metrics


def test_dropped_trace_raises_instead_of_counting_as_failure(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mlflow_eval, "_trial_verdicts", lambda run_id: {"a": True})
    monkeypatch.setattr(mlflow.genai, "evaluate", lambda **kw: None)
    with pytest.raises(RuntimeError, match="no failure_category verdict"):
        mlflow_eval.run_trials(
            [], ["a", "b"], None, [], k=1, model_id=None, lineage={}, run_name="r"
        )
