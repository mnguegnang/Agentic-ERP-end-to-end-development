"""Point erp-intent-classifier@champion at a registered version (MLflow blueprint WP11).

Manual on purpose: run it after accepting the cross-validation result. Exits 1
for a version whose label set misses a current intent.

    MLFLOW_TRACKING_URI=http://localhost:5001 python backend/scripts/promote_intent_classifier.py 3
"""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    from app.agents import dspy_registry
    from app.observability import mlflow_setup

    if mlflow_setup._configure() is None:
        print("MLflow is not configured (MLFLOW_TRACKING_URI empty or server down).")
        return 2
    return dspy_registry.promote(argv[0])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
