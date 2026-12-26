"""DSPy intent-classifier lifecycle in the MLflow Model Registry (blueprint WP11).

* Compile: ``enable_compile_autolog()`` turns on ``mlflow.dspy.autolog`` (a
  run per optimizer ``compile`` with child runs per ``Evaluate``);
  ``log_compiled()`` registers the program as ``erp-intent-classifier`` and
  tags the version with the LM and the label set. No alias is moved.
* Promote: ``promote(version)`` points ``@champion`` at a version, and refuses
  one whose label set misses a current intent (it could never emit that label).
* Serve: ``load_champion()`` returns the ``@champion`` program, used when
  ``agent.intent_classifier_source`` is ``registry``. Every failure returns
  None so the caller falls back to the file artifact, then to zero-shot.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

from app.api.schemas import VALID_INTENTS
from app.observability import spans

logger = logging.getLogger(__name__)

MODEL_NAME = "erp-intent-classifier"
ALIAS = "champion"


def label_set_sha(labels: set[str] | frozenset[str] | list[str]) -> str:
    return hashlib.sha256(",".join(sorted(labels)).encode()).hexdigest()[:12]


def enable_compile_autolog() -> bool:
    if not spans.enabled():
        return False
    import mlflow

    mlflow.dspy.autolog(log_compiles=True, log_evals=True, log_traces_from_compile=False)
    return True


def log_compiled(compiled: Any, *, llm: str) -> str | None:
    """Register ``compiled``; returns the new version number, or None."""
    if not spans.enabled():
        return None
    try:
        import mlflow

        info = mlflow.dspy.log_model(
            compiled, name="intent_classifier", registered_model_name=MODEL_NAME
        )
        version = str(info.registered_model_version)
        client = mlflow.MlflowClient()
        labels = sorted(VALID_INTENTS)
        for key, value in (
            ("llm", llm),
            ("label_set_sha", label_set_sha(labels)),
            ("labels", json.dumps(labels)),
        ):
            client.set_model_version_tag(MODEL_NAME, version, key, value)
        return version
    except Exception as exc:
        logger.warning("could not register the compiled classifier: %s", exc)
        return None


def version_labels(version: str) -> set[str]:
    import mlflow

    mv = mlflow.MlflowClient().get_model_version(MODEL_NAME, version)
    return set(json.loads(mv.tags.get("labels", "[]")))


def missing_intents(version: str) -> set[str]:
    return set(VALID_INTENTS) - version_labels(version)


def promote(version: str) -> int:
    """Move ``@champion`` to ``version``; exit code 1 if its label set is stale."""
    import mlflow

    missing = missing_intents(version)
    if missing:
        print(f"refusing to promote v{version}: cannot emit {sorted(missing)}; recompile")
        return 1
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, ALIAS, version)
    print(f"{MODEL_NAME}@{ALIAS} -> v{version}")
    return 0


def load_champion() -> Any | None:
    """The ``@champion`` program, or None (caller falls back)."""
    if not spans.enabled():
        return None
    try:
        import mlflow

        version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version
        program = mlflow.dspy.load_model(f"models:/{MODEL_NAME}@{ALIAS}")
        stale = missing_intents(str(version))
        if stale:
            logger.warning(
                "%s@%s (v%s) cannot emit %s; recompile and promote a new version",
                MODEL_NAME,
                ALIAS,
                version,
                sorted(stale),
            )
        logger.info("DSPy intent classifier served from %s@%s (v%s)", MODEL_NAME, ALIAS, version)
        return program
    except Exception as exc:
        logger.warning("registry classifier unavailable (%s); falling back to file", exc)
        return None


def start_compile_run(params: dict[str, Any]) -> bool:
    """Open the compile run (autolog nests optimizer runs under it). False if disabled."""
    from app.observability import mlflow_setup

    if mlflow_setup._configure() is None:
        return False
    import mlflow

    enable_compile_autolog()
    mlflow.start_run(run_name=f"intent-compile-{params.get('llm')}-{params.get('auto')}")
    mlflow.log_params({**params, "label_set_sha": label_set_sha(VALID_INTENTS)})
    return True


def log_compile_metrics(baseline_pct: float, compiled_pct: float) -> None:
    if spans.enabled():
        import mlflow

        mlflow.log_metrics(
            {"dev_accuracy_baseline": baseline_pct, "dev_accuracy_compiled": compiled_pct}
        )


def end_compile_run(status: str = "FINISHED") -> None:
    if spans.enabled():
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.end_run(status=status)
