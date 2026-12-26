"""Deprecated: use ``app.observability`` (``app.observability.mlflow_setup``).

This module is an alias, not a copy: ``sys.modules`` points
``app.mlflow_tracking`` at ``app.observability.mlflow_setup``, so code and
tests that patch ``app.mlflow_tracking.get_settings`` or its ``_state`` still
affect the functions that run.
"""

from __future__ import annotations

import sys

from app.observability import mlflow_setup as _impl

sys.modules[__name__] = _impl
