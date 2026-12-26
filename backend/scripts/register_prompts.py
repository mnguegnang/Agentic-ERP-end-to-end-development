"""Register the app's prompts in the MLflow Prompt Registry (MLflow blueprint WP7).

Idempotent: a prompt gets a new version only when the code constant differs
from the registry's latest version. The ``production`` alias (what the app
serves) moves to the newest version only with ``--promote``.

    MLFLOW_TRACKING_URI=http://localhost:5001 python backend/scripts/register_prompts.py
    ... --promote          # point @production at the newest versions
    ... --out results/G7_prompts.txt

No LLM calls. Needs a tracking server (or sqlite URI) with the prompt registry.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def register_all(promote: bool, git_sha: str) -> list[dict[str, Any]]:
    """Register changed prompts; optionally promote. Returns one row per prompt."""
    import mlflow
    from app import prompts

    rows: list[dict[str, Any]] = []
    for spec in prompts.CATALOG:
        template = prompts.registry_template(spec)
        latest = mlflow.genai.load_prompt(f"prompts:/{spec.name}@latest", allow_missing=True)
        created = latest is None or latest.template != template
        if created:
            latest = mlflow.genai.register_prompt(
                name=spec.name,
                template=template,
                commit_message=f"from code @ {git_sha}",
                tags={"source": "code", "git_sha": git_sha},
            )
        assert latest is not None
        if promote:
            mlflow.genai.set_prompt_alias(spec.name, prompts.ALIAS, int(latest.version))
        production = mlflow.genai.load_prompt(
            f"prompts:/{spec.name}@{prompts.ALIAS}", allow_missing=True
        )
        rows.append(
            {
                "name": spec.name,
                "version": int(latest.version),
                "created": created,
                "production": int(production.version) if production is not None else None,
            }
        )
    return rows


def _table(rows: list[dict[str, Any]]) -> str:
    lines = [f"{'name':40} {'latest':>6} {'new':>4} {'@production':>11}"]
    for r in rows:
        prod = "-" if r["production"] is None else str(r["production"])
        new = "yes" if r["created"] else "no"
        lines.append(f"{r['name']:40} {r['version']:>6} {new:>4} {prod:>11}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--promote", action="store_true", help="move @production to newest")
    parser.add_argument("--out", type=Path, default=None, help="also write the table here")
    args = parser.parse_args()

    from app.observability import mlflow_setup, versioning

    if mlflow_setup._configure() is None:
        print("MLflow is not configured (MLFLOW_TRACKING_URI empty or server down).")
        return 1
    table = _table(register_all(promote=args.promote, git_sha=versioning.git_sha()))
    print(table)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
