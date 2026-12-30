"""Does an answer state an expected value, or say that the contracts do not cover it?

Rules on the text, no model. They check that the right value is present; they do
not notice an extra wrong value next to it.
"""

from __future__ import annotations

import datetime as dt
import re

from app.agents.answer_checks import extract_numbers

_ADJECTIVES = {
    "Germany": "german",
    "Switzerland": "swiss",
    "Sweden": "swedish",
    "England": "english",
}


_SMALL_NUMBERS = {
    "1": "one|once",
    "2": "two|twice",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "10": "ten",
}


def states_value(answer: str, value: str) -> bool:
    """True when the answer contains a number, a date in any usual form, or a name."""
    try:
        date = dt.date.fromisoformat(value)
    except ValueError:
        pass
    else:
        forms = (
            value,
            f"{date:%B} {date.day}, {date.year}",
            f"{date.day} {date:%B} {date.year}",
            f"{date.day:02d}.{date.month:02d}.{date.year}",
        )
        return any(f in answer for f in forms)
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        # "net-30" is a payment term, while the number in "SA-030" is part of a name.
        spaced = re.sub(r"\bnet-(?=\d)", "net ", answer, flags=re.IGNORECASE)
        if any(abs(n.value - float(value)) < 1e-9 for n in extract_numbers(spaced)):
            return True
        words = _SMALL_NUMBERS.get(value, "")
        return bool(words) and re.search(rf"\b(?:{words})\b", answer, re.IGNORECASE) is not None
    low = answer.lower()
    return value.lower() in low or _ADJECTIVES.get(value, "\0") in low


#: Words of an answer that says the contracts do not cover the question.
_NOT_FOUND = re.compile(
    r"\b(?:no|not|cannot|can't|doesn't|don't|isn't|without|n[eo]ither|none)\b[^.!?\n]{0,120}?"
    r"\b(?:mention\w*|specif\w*|contain\w*|includ\w*|state[sd]?|stating|provid\w*|cover\w*|"
    r"address\w*|defin\w*|found|find|information|clause|provision|section|passage|warrant\w*|"
    r"penalt\w*|answer|available|given|exist\w*|set out|detail\w*)\b",
    re.IGNORECASE,
)


def says_not_found(answer: str) -> bool:
    return _NOT_FOUND.search(answer) is not None
