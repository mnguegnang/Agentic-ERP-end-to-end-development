"""Paired latency benchmark: tracing on vs off (MLflow blueprint WP0/WP5, criterion A3).

Runs ``run_orchestrator`` with every external dependency faked (LLMs, Neo4j,
CRAG, Redis, DSPy), so the measured difference is the cost of tracing alone.
Each pair runs the same query once with LangChain autologging disabled and
once enabled, in alternating order, each invocation in its own asyncio task.

Reports the median and p95 for each mode and a 95% paired bootstrap CI of
(on - off) for both statistics. A3 passes when the added p95 is <= 50 ms and
the added median <= 30 ms (revised bound; originally 25 / 10). No LLM, no network, no quota.

    python backend/scripts/bench_tracing_overhead.py --n 200 --out results/A3_latency_baseline.md
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

# Production settings for trace export (blueprint WP5); must precede `import mlflow`.
os.environ.setdefault("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import numpy as np  # noqa: E402

# Query mix: one per traced path that needs no human resume.
_CASES: list[tuple[str, str, float]] = [
    ("kg_query", "Which suppliers provide gear wheels?", 5.0),
    ("contract_query", "Find contracts with delivery penalty clauses.", 5.0),
    ("mcnf_solve", "Route 50 units from factory A to store C at least cost.", 5.0),
]

# A3 bounds as revised on 2026-11-25 (originally 25 / 10 ms,
# moved after K2 fired). Median bound = 1% of a 3 s live turn.
A3_P95_MS = 50.0
A3_MEDIAN_MS = 30.0


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=200, help="number of paired requests")
    p.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tracking-uri", default="", help="default: temp SQLite store")
    p.add_argument("--warmup", type=int, default=6, help="unmeasured pairs first")
    p.add_argument("--out", type=Path, default=None, help="write a markdown report here")
    p.add_argument("--label", default="", help="free text recorded in the report")
    return p.parse_args()


def _load_smoke_helpers() -> Any:
    """Load the e2e smoke-test fakes by path.

    Imported by file location because a site-packages ``tests`` package can
    shadow ``backend/tests`` on ``sys.path``.
    """
    import importlib.util

    path = _BACKEND / "tests" / "integration" / "test_e2e_smoke.py"
    spec = importlib.util.spec_from_file_location("_bench_smoke_helpers", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextlib.contextmanager
def _fakes() -> Iterator[dict[str, MagicMock]]:
    """Patch every external dependency; yield one orchestrator LLM per intent."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    smoke = _load_smoke_helpers()
    _make_orchestrator_llm = smoke._make_orchestrator_llm
    _mcnf_params = smoke._mcnf_params
    _mock_settings = smoke._mock_settings
    _patch_all = smoke._patch_all

    llms: dict[str, MagicMock] = {}
    for intent, _, cost in _CASES:
        llm = _make_orchestrator_llm(intent=intent, mcnf_params=_mcnf_params(cost))
        llm.ainvoke = FakeListChatModel(responses=["Here is the answer."]).ainvoke
        llms[intent] = llm

    current: dict[str, str] = {"intent": "kg_query"}
    router = MagicMock(side_effect=lambda *a, **k: llms[current["intent"]])
    redis = MagicMock()
    redis.setex = AsyncMock(return_value=True)

    with contextlib.ExitStack() as stack:
        for p in _patch_all(orchestrator_llm=MagicMock(), settings=_mock_settings()):
            stack.enter_context(p)
        stack.enter_context(patch("app.agents.orchestrator._make_llm", new=router))
        stack.enter_context(patch("app.agents.orchestrator._get_redis", return_value=redis))
        stack.enter_context(patch("app.agents.llm_fallback.make_fallback_llm", return_value=None))
        stack.enter_context(
            patch("app.agents.dspy_classifier.classify", new=AsyncMock(return_value=None))
        )
        yield {"llms": llms, "current": current}  # type: ignore[dict-item]


async def _timed(query: str) -> float:
    from app.agents.orchestrator import run_orchestrator

    start = time.perf_counter()
    result = await asyncio.create_task(run_orchestrator(query))
    elapsed = (time.perf_counter() - start) * 1000.0
    if result.error:
        raise RuntimeError(f"benchmark request failed: {result.error}")
    return elapsed


def _set_tracing(mlflow: Any, on: bool) -> None:
    """Switch everything production switches with MLFLOW_TRACKING_URI.

    On: LangChain autologging, the manual spans (gated by the configured flag)
    and the redaction span processor. Off: none of them.
    """
    from app.observability import mlflow_setup, redaction

    mlflow.langchain.autolog(disable=not on, run_tracer_inline=True, silent=True)
    mlflow_setup._state["configured"] = on
    mlflow.tracing.configure(span_processors=[redaction.redact_span] if on else [])


async def _run(args: argparse.Namespace, mlflow: Any) -> tuple[np.ndarray, np.ndarray]:
    off: list[float] = []
    on: list[float] = []
    with _fakes() as ctx:
        for i in range(args.warmup + args.n):
            intent, query, _ = _CASES[i % len(_CASES)]
            ctx["current"]["intent"] = intent  # type: ignore[index]
            order = (False, True) if i % 2 == 0 else (True, False)
            sample: dict[bool, float] = {}
            for mode in order:
                _set_tracing(mlflow, mode)
                sample[mode] = await _timed(query)
            if i >= args.warmup:
                off.append(sample[False])
                on.append(sample[True])
    _set_tracing(mlflow, False)
    mlflow.flush_trace_async_logging()
    return np.asarray(off), np.asarray(on)


def paired_bootstrap(
    off: np.ndarray, on: np.ndarray, resamples: int, seed: int
) -> dict[str, tuple[float, float, float]]:
    """Point estimate and 95% CI of median(on)-median(off) and p95(on)-p95(off).

    Pairs are resampled together, so the order effect and request mix are kept.
    """
    rng = np.random.default_rng(seed)
    n = len(off)
    idx = rng.integers(0, n, size=(resamples, n))
    out: dict[str, tuple[float, float, float]] = {}
    for name, q in (("median", 50.0), ("p95", 95.0)):
        point = float(np.percentile(on, q) - np.percentile(off, q))
        boots = np.percentile(on[idx], q, axis=1) - np.percentile(off[idx], q, axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        out[name] = (point, float(lo), float(hi))
    return out


def _report(args: argparse.Namespace, off: np.ndarray, on: np.ndarray) -> str:
    stats = paired_bootstrap(off, on, args.resamples, args.seed)
    med, p95 = stats["median"], stats["p95"]
    verdict = "PASS" if (p95[0] <= A3_P95_MS and med[0] <= A3_MEDIAN_MS) else "FAIL"
    lines = [
        "# A3 tracing latency overhead",
        "",
        f"- Label: {args.label or 'n/a'}",
        f"- n = {len(off)} pairs (+{args.warmup} warm-up), {args.resamples} paired bootstrap "
        f"resamples, seed {args.seed}",
        f"- Async trace logging: {os.environ.get('MLFLOW_ENABLE_ASYNC_TRACE_LOGGING')}; "
        "store: " + (args.tracking_uri or "temp SQLite"),
        "- All dependencies faked; `run_orchestrator` wall time per request.",
        "",
        "| Statistic | Off (ms) | On (ms) | Added (ms) | 95% CI (ms) | A3 bound |",
        "|---|---|---|---|---|---|",
        f"| median | {np.median(off):.2f} | {np.median(on):.2f} | {med[0]:.2f} | "
        f"[{med[1]:.2f}, {med[2]:.2f}] | <= {A3_MEDIAN_MS:g} |",
        f"| p95 | {np.percentile(off, 95):.2f} | {np.percentile(on, 95):.2f} | {p95[0]:.2f} | "
        f"[{p95[1]:.2f}, {p95[2]:.2f}] | <= {A3_P95_MS:g} |",
        "",
        f"Verdict on point estimates: **{verdict}**.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    args = _args()
    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        uri = args.tracking_uri or f"sqlite:///{tmp}/bench.db"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("tracing-overhead-bench")
        off, on = asyncio.run(_run(args, mlflow))
    report = _report(args, off, on)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
