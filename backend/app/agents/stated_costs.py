"""Did the user state the unit costs that the model extracted?

A model asked for a required cost may fill in a value the user never gave. The
plan is then called OPTIMAL at an invented total, and that total also decides
whether a manager is asked. This check compares each extracted unit cost with
the prices written in the question.

A number counts as a price when it follows a cost word or carries a currency.
Other numbers count too, unless they are a label ("node 1"), a count ("6000
units"), a percentage, or already used up by another extracted value such as a
capacity. A derived price ("500 for 100 units") is not recognised: the user is
asked instead, which is the safe direction.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from pydantic import BaseModel

_COST_FIELDS = frozenset({"cost_per_unit", "cost_mean", "holding_cost", "cost"})
#: Indices and values with a default: they need not occur in the question.
_IGNORED_FIELDS = frozenset({"predecessors", "omega", "service_level"})

_CURRENCY = r"[$€£]|(?:eur|euros?|usd|dollars?|gbp|pounds?)(?![a-z])"
_CENTS = r"¢|(?:cents?|ct)(?![a-z])"
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6}

_COST_BEFORE = re.compile(
    r"(?:\b|_)(?:costs?|costing|prices?|priced)"
    r"(?:_per_unit|\s*(?:per|/)\s*\w+)?\s*(?:is|are|of|at|[:=~])?\s*$"
)
_LABEL_BEFORE = re.compile(
    r"\b(?:nodes?|stages?|suppliers?|plants?|stores?|hubs?|sites?|arcs?|routes?|warehouses?"
    r"|factory|customers?|dcs?|components?|echelons?|vendors?|depots?|number|no\.?)\s*#?\s*$"
)
_COUNT_AFTER = re.compile(
    r"\s*-?\s*(?:units?|pieces|pcs|items|nodes?|stages?|suppliers?|plants?|stores?|hubs?|sites?"
    r"|arcs?|routes?|warehouses?|customers?|components?|echelons?|trucks?|vehicles?|days?"
    r"|weeks?|months?|periods?)\b"
)
_NUMBER = re.compile(
    rf"(?<![\w.])(?<!\w-)(?P<cur>(?:{_CURRENCY})\s?)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.\d+|\d+)"
    r"(?:\s?(?P<scale>k|m|thousand|million)(?![a-z]))?"
    rf"(?:\s?(?P<after>%|{_CURRENCY}|{_CENTS}))?"
    r"(?!\w|\.\d)"
)
_DECIMAL_COMMA = re.compile(r"(?<![\w.,])(\d+),(\d{1,2})(?![\d,])")
_FREE = re.compile(r"\b(?:free|(?:no|zero|without)\s+(?:\w+\s+)?costs?|no charge)\b")

_WORDS = {
    w: n
    for n, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
} | {
    w: n * 10
    for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)
}
_WORD = "|".join([*_WORDS, "hundred", "thousand"])
_WORD_NUMBER = re.compile(rf"\b(?:{_WORD})(?:[\s-]+(?:{_WORD}))*\b")
_PRICE_AFTER = re.compile(
    rf"\s*(?:{_CURRENCY}|{_CENTS}|per\s|each\b|apiece\b|an?\s+(?:unit|piece)\b)"
)


def _words_to_digits(text: str) -> str:
    """Rewrite number words that are prices; "over one arc" stays as it is."""

    def replace(m: re.Match[str]) -> str:
        if not (_PRICE_AFTER.match(text, m.end()) or _COST_BEFORE.search(text[: m.start()])):
            return m.group(0)
        total = part = 0
        for word in re.split(r"[\s-]+", m.group(0)):
            if word == "hundred":
                part = max(part, 1) * 100
            elif word == "thousand":
                total, part = total + max(part, 1) * 1000, 0
            else:
                part += _WORDS[word]
        return str(total + part)

    return _WORD_NUMBER.sub(replace, text)


def _prices(query: str) -> tuple[set[float], Counter[float]]:
    """(numbers marked as prices, how often each other candidate number occurs)."""
    text = _words_to_digits(query.lower())
    marked: set[float] = {0.0} if _FREE.search(text) else set()
    plain: Counter[float] = Counter()
    for m in _DECIMAL_COMMA.finditer(text):
        plain[float(f"{m.group(1)}.{m.group(2)}")] += 1
    for m in _NUMBER.finditer(text):
        value = float(m.group("num").replace(",", "")) * _SCALE.get(m.group("scale") or "", 1.0)
        after = m.group("after") or ""
        before = text[: m.start()]
        if after == "%":
            continue
        if re.fullmatch(_CENTS, after):
            marked.add(value / 100)
        elif m.group("cur") or after or _COST_BEFORE.search(before):
            marked.add(value)
        elif not (_LABEL_BEFORE.search(before) or _COUNT_AFTER.match(text, m.end())):
            plain[value] += 1
    return marked, plain


def _collect(value: Any, costs: list[float], others: set[float], field: str = "") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in _IGNORED_FIELDS:
                _collect(item, costs, others, key)
    elif isinstance(value, list):
        for item in value:
            _collect(item, costs, others, field)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        if field in _COST_FIELDS:
            costs.append(float(value))
        else:
            others.add(float(value))


def unstated_costs(query: str, params: BaseModel) -> list[float]:
    """Extracted unit costs the question does not state, without duplicates."""
    costs: list[float] = []
    others: set[float] = set()
    _collect(params.model_dump(), costs, others)
    marked, plain = _prices(query)

    def stated(cost: float) -> bool:
        if any(math.isclose(cost, p, rel_tol=1e-9) for p in marked):
            return True
        # "capacity 9000" mentions 9000 once, for the capacity: not also a price.
        return plain[cost] > (1 if cost in others else 0)

    return [c for c in dict.fromkeys(costs) if not stated(c)]
