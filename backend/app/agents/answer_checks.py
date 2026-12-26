"""Deterministic numeric grounding check for synthesized answers (P2).

The solver output, the knowledge-graph records and the contract excerpt are the
ground truth in this system. A number in the written answer that does not
appear in the context the LLM was given is either an arithmetic step the user
cannot audit or an invented figure, so it is flagged.

A number is grounded when some context number equals it after rounding to the
precision the answer shows ("$1,235" is grounded by 1234.567). Bare integers up
to ``small_int_max`` are not checked: they are mostly list markers and counts.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_SCALE = {
    "%": 1.0,
    "k": 1e3,
    "K": 1e3,
    "thousand": 1e3,
    "M": 1e6,
    "million": 1e6,
    "bn": 1e9,
    "billion": 1e9,
}

# A digit glued to a word character, a decimal point, a slash, or an
# identifier hyphen ("C-007", "S1", "2nd") is part of an identifier.
_NUMBER = re.compile(
    r"(?<![\w.$€£/])(?<!\w-)"
    r"(?P<cur>[$€£])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:(?P<pct>%)|\s?(?P<word>thousand|million|billion|bn)\b|(?P<abbr>[kKM])\b)?"
    r"(?![\w%])"
)


@dataclass(frozen=True)
class NumberMention:
    raw: str
    value: float
    tolerance: float  # half a unit of the last digit shown
    is_percent: bool
    is_bare_int: bool


def extract_numbers(text: str) -> list[NumberMention]:
    mentions: list[NumberMention] = []
    for m in _NUMBER.finditer(text):
        num = m.group("num")
        unit = m.group("pct") or m.group("word") or m.group("abbr") or ""
        scale = 1.0 if unit == "%" else _SCALE.get(unit, 1.0)
        decimals = len(num.split(".")[1]) if "." in num else 0
        mentions.append(
            NumberMention(
                raw=m.group(0),
                value=float(num.replace(",", "")) * scale,
                tolerance=0.5 * 10.0**-decimals * scale,
                is_percent=unit == "%",
                is_bare_int=not (m.group("cur") or unit) and decimals == 0,
            )
        )
    return mentions


def _candidates(context: str) -> list[float]:
    values: list[float] = []
    for c in extract_numbers(context):
        values.append(abs(c.value))
        if c.is_percent:
            values.append(abs(c.value) / 100)  # "25%" grounds "0.25"
        elif abs(c.value) <= 1:
            values.append(abs(c.value) * 100)  # 0.25 grounds "25%"
    return values


def ungrounded_numbers(answer: str, context: str, *, small_int_max: int = 10) -> list[str]:
    """Raw text of every number in ``answer`` that the context does not support."""
    candidates = _candidates(context)
    flagged: list[str] = []
    for m in extract_numbers(answer):
        if m.is_bare_int and m.value <= small_int_max:
            continue
        # 1e-9 absorbs float noise in the tolerance comparison.
        if not any(abs(abs(m.value) - c) <= m.tolerance + 1e-9 for c in candidates):
            flagged.append(m.raw)
    return flagged


_NO_PLAN = re.compile(
    r"\b(?:no|not a)\s+(?:feasible\s+|valid\s+)?(?:plan|solution)"
    r"\s+(?:exists?|was found|is possible)"
    r"|\binfeasible\b|\bnot feasible\b",
    re.IGNORECASE,
)
_TOTAL_COST = re.compile(
    r"\btotal cost\b"
    r"(?:[\s*:=~]|\b(?:is|of|was|would|be|about|around|approximately|only|comes|to|at)\b)*"
    r"(?P<amount>[$€£]?\d[\d,]*(?:\.\d+)?"
    r"(?:\s?(?:thousand|million|billion|bn)\b|[kKM]\b)?)",
    re.IGNORECASE,
)


def contradictions(answer: str, solver_out: dict[str, Any]) -> list[str]:
    """Claims in ``answer`` that the solver result contradicts.

    ``ungrounded_numbers`` accepts any figure that occurs somewhere in the
    context, so it misses a real figure used as the total cost and an inverted
    status. Swapped quantities and small counts are still not detected.
    """
    found: list[str] = []
    if solver_out.get("status") in ("OPTIMAL", "FEASIBLE"):
        found += [m.group(0) for m in _NO_PLAN.finditer(answer)]
    total = solver_out.get("total_cost")
    if isinstance(total, int | float) and not isinstance(total, bool):
        for match in _TOTAL_COST.finditer(answer):
            for m in extract_numbers(match.group("amount")):
                if abs(m.value - total) > m.tolerance + 1e-9:
                    found.append(match.group(0))
    return found


def solver_context(solver_out: dict[str, Any], budget: int = 6000) -> str:
    """Compact JSON of a solver result that fits ``budget`` characters.

    Replaces the old blind ``[:800]`` cut, which could drop the very fields the
    answer has to cite. Scalars (status, total_cost, ...) are always kept;
    long lists are shortened and the number of omitted items is recorded.
    """

    def dump(obj: Any) -> str:
        return json.dumps(obj, separators=(",", ":"), default=str)

    text = dump(solver_out)
    if len(text) <= budget:
        return text
    for keep in (20, 10, 5, 2, 1, 0):
        trimmed: dict[str, Any] = {}
        for key, value in solver_out.items():
            if isinstance(value, list) and len(value) > keep:
                trimmed[key] = value[:keep]
                trimmed[f"{key}_omitted"] = len(value) - keep
            elif isinstance(value, dict) and len(dump(value)) > budget // 4 and keep == 0:
                trimmed[f"{key}_omitted"] = len(value)
            else:
                trimmed[key] = value
        text = dump(trimmed)
        if len(text) <= budget:
            return text
    scalars = {k: v for k, v in solver_out.items() if not isinstance(v, list | dict)}
    return dump(scalars)[:budget]
