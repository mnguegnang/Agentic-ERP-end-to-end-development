"""What a passage does not say itself: which contract it is from and whether it applies.

"Payment shall be due net 30 days" names no supplier, no contract and no date.
``passage_label`` puts that in front of the passage for embedding, keyword search,
reranking and the answer prompt. ``search_groups`` reads from the question which
contracts can answer it, and ``add_amendments`` attaches the amendment that
changed a retrieved clause.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping, Sequence
from typing import Any

_TYPE_NAMES = {
    "supply": "supply agreement",
    "nda": "non-disclosure agreement (NDA)",
    "quality": "quality agreement",
    "amendment": "amendment",
}

#: Numbers stay whole ("1.5"); everything else is split at punctuation, so that
#: "0021," matches "0021" and "TQ-Electronics" matches "TQ Electronics".
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+")

_CONTRACT_NUMBER = re.compile(r"\b(?:SA|NDA|QA)-\d{3}(?:-A\d+)?\b", re.IGNORECASE)
_SUPPLIER_ID = re.compile(r"\bsupplier\s+(?:no\.?\s*|number\s+|id\s+|#\s*)?(\d+)\b", re.IGNORECASE)

#: A question about the past or the future needs contracts that are not in force.
_OTHER_TIME = re.compile(
    r"\b(?:(?:19|20)\d\d|expired|former(?:ly)?|previous(?:ly)?|earlier|original(?:ly)?|old|"
    r"superseded|terminated|used to|history|was|were|did|upcoming|future|not yet)\b",
    re.IGNORECASE,
)


_LEGAL_FORM = re.compile(
    r"[\s,]+(?:gmbh|ab|ag|kg|co|corp|corporation|inc|ltd|limited|llc|plc|sa|srl|bv|nv)\.?$",
    re.IGNORECASE,
)

#: Contract types a question can name. Amendments of a supply agreement are added
#: by ``add_amendments``, so they need not match here.
_TYPE_WORDS = {
    "supply": re.compile(r"\bsupply (?:agreement|contract)s?\b", re.IGNORECASE),
    "nda": re.compile(r"\b(?:ndas?|non-disclosure agreements?)\b", re.IGNORECASE),
    "quality": re.compile(r"\bquality (?:assurance )?(?:agreement|contract)s?\b", re.IGNORECASE),
    "amendment": re.compile(r"\bamendments?\b", re.IGNORECASE),
}

#: "Which of our agreements ...", "How many contracts ...": every contract counts.
_LIST = re.compile(
    r"\b(?:which|what|how many|list|show|name|all|any|every|count)\b[^.?!]{0,60}"
    r"\b(?:contracts|agreements|ndas|amendments)\b",
    re.IGNORECASE,
)
REGISTER_ID = "register"
#: Passages of one clause that a list question may add.
_MAX_LIST_PASSAGES = 40

#: More than this many suppliers or contracts in one question are searched together.
_MAX_GROUPS = 3


def tokenize(text: str) -> list[str]:
    """Keyword-search tokens, for passages and questions alike."""
    return _TOKEN.findall(text.lower())


def _date(value: Any) -> dt.date | None:
    return dt.date.fromisoformat(value) if isinstance(value, str) else value


def passage_label(row: Mapping[str, Any]) -> str:
    """One line that says where a passage is from; empty for data without contract fields.

    It holds only facts that do not change with time, because it is embedded.
    """
    number = row.get("contract_number")
    if not number:
        return ""
    supplier = f"{row.get('supplier_name')} (supplier {row.get('supplier_id')})"
    dates = f"{row.get('effective_date')} to {row.get('expiry_date')}"
    if row.get("parent_number"):
        what = f"Amendment {number} to contract {row['parent_number']} with {supplier}"
    else:
        kind = _TYPE_NAMES.get(str(row.get("contract_type")), "contract")
        what = f"Contract {number} with {supplier}, {kind}"
    label = f"{what}, subject {row.get('subject')}, dated {dates}."
    if row.get("section") and row["section"] != "0":
        name = (
            row["section"] if str(row["section"]).startswith("EX") else f"Section {row['section']}"
        )
        label += f" {name}: {row.get('section_title')}."
    return label


def in_force(row: Mapping[str, Any], today: dt.date) -> bool:
    """True when the contract applies today. Data without dates is never filtered out."""
    start, end = _date(row.get("effective_date")), _date(row.get("expiry_date"))
    ended = _date(row.get("terminated_on"))
    if start is None or end is None:
        return True
    return start <= today <= end and (ended is None or ended > today)


def status_text(row: Mapping[str, Any], today: dt.date) -> str:
    """Status of the passage today, in words for the reranker and the answer prompt."""
    if not row.get("contract_number"):
        return ""
    ended = _date(row.get("terminated_on"))
    start, end = _date(row.get("effective_date")), _date(row.get("expiry_date"))
    if ended is not None and ended <= today:
        return f"Not in force: terminated on {ended}."
    if start is not None and start > today:
        return f"Not in force yet: starts on {start}."
    if end is not None and end < today:
        return f"Not in force: expired on {end}."
    newer = row.get("superseded_by")
    if newer and row.get("parent_number"):
        return f"No longer applies: replaced by amendment {newer}."
    if newer:
        return f"In force, but this section was changed by amendment {newer}, which prevails."
    return "In force."


def indexed_text(row: Mapping[str, Any]) -> str:
    """Text used for embedding, keyword search and reranking. The passage itself is unchanged."""
    parts = (passage_label(row), row.get("context_prefix"), row.get("chunk_text"))
    return "\n\n".join(str(p) for p in parts if p)


def named_suppliers(query: str, names: Mapping[int, str]) -> set[int]:
    """Ids of the suppliers a question names: by name, name without legal form, or "supplier 2"."""

    def mentioned(name: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query, re.IGNORECASE) is not None

    by_id = {int(n) for n in _SUPPLIER_ID.findall(query)} & set(names)
    full = {sid for sid, name in names.items() if mentioned(name)}
    # The short form of a name that is already found in full adds nothing, but a
    # second supplier may be written without its legal form.
    short = {sid for sid, name in names.items() if mentioned(_LEGAL_FORM.sub("", name))}
    longest = {sid for sid in short if not _part_of_another(names, sid, full | short)}
    return by_id | full | longest


def _part_of_another(names: Mapping[int, str], sid: int, found: set[int]) -> bool:
    """True for "Pacific Metals" when the question names "Pacific Metals Europe"."""
    own = _LEGAL_FORM.sub("", names[sid]).lower()
    return any(own != other and own in other for i in found - {sid} if (other := names[i].lower()))


def search_groups(
    query: str, corpus: Sequence[Mapping[str, Any]], today: dt.date
) -> list[frozenset[int] | None]:
    """Contract ids to search, one group per supplier or contract that is compared.

    Order of precedence: contract numbers in the question, then supplier names.
    Contracts that are not in force are left out unless the question gives a
    year or asks about the past or the future. ``[None]`` means no restriction.
    """
    rows = [r for r in corpus if r.get("contract_number")]
    if not rows:
        return [None]

    numbers = list(dict.fromkeys(m.upper() for m in _CONTRACT_NUMBER.findall(query)))
    families = [
        frozenset(
            r["contract_id"]
            for r in rows
            if number in (r["contract_number"], r.get("parent_number"))
        )
        for number in numbers
    ]
    if families := [f for f in families if f]:
        return _limited(families)

    if not _OTHER_TIME.search(query):
        rows = [r for r in rows if in_force(r, today)] or rows
    names = {r["supplier_id"]: str(r["supplier_name"]) for r in rows}
    named = named_suppliers(query, names)
    if not named:
        return [_narrowed(query, rows)]
    return _limited(
        [_narrowed(query, [r for r in rows if r["supplier_id"] == s]) for s in sorted(named)]
    )


def _narrowed(query: str, rows: Sequence[Mapping[str, Any]]) -> frozenset[int]:
    """Contracts of the type and subject that the question names, if it names any."""
    types = {name for name, words in _TYPE_WORDS.items() if words.search(query)}
    low = query.lower()
    for fits in (
        lambda r: not types or r.get("contract_type") in types,
        lambda r: str(r.get("subject", "")).lower() in low,
    ):
        rows = [r for r in rows if fits(r)] or rows
    return frozenset(r["contract_id"] for r in rows)


def _limited(groups: list[frozenset[int]]) -> list[frozenset[int] | None]:
    if len(groups) <= _MAX_GROUPS:
        return list(groups)
    return [frozenset().union(*groups)]


def add_amendments(
    docs: Sequence[Mapping[str, Any]], corpus: Sequence[Mapping[str, Any]], today: dt.date
) -> list[dict[str, Any]]:
    """Add the amendment in effect to every retrieved section that it changed.

    The search may return the original clause without the amendment, and the
    original alone gives a wrong answer that looks right.
    """
    changes: dict[tuple[Any, Any], Mapping[str, Any]] = {}
    for row in corpus:
        start = _date(row.get("effective_date"))
        if not row.get("parent_number") or start is None or start > today:
            continue
        if row.get("section") in (None, "0"):
            continue
        key = (row["parent_number"], row["section"])
        if key not in changes or str(changes[key]["effective_date"]) < str(row["effective_date"]):
            changes[key] = row

    out: list[dict[str, Any]] = []
    present = {str(d.get("id")) for d in docs}
    for doc in docs:
        own = doc.get("contract_number")
        latest = changes.get((doc.get("parent_number") or own, doc.get("section")))
        if latest is None or latest["contract_number"] == own:
            out.append(dict(doc))
            continue
        out.append({**doc, "superseded_by": latest["contract_number"]})
        if str(latest["id"]) not in present:
            present.add(str(latest["id"]))
            out.append(dict(latest))
    return out


def without_names(query: str, rows: Sequence[Mapping[str, Any]]) -> str:
    """The question without the suppliers, subjects and numbers that chose the contracts.

    Inside one side of a comparison these words no longer tell passages apart, but
    they pull up the opening part, which repeats them, instead of the clause.
    """
    words = {str(r[k]) for r in rows for k in ("supplier_name", "subject") if r.get(k)}
    words |= {_LEGAL_FORM.sub("", w) for w in words}
    for word in sorted(words, key=len, reverse=True):
        query = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", " ", query, flags=re.IGNORECASE)
    return " ".join(_CONTRACT_NUMBER.sub(" ", query).split())


def asks_for_list(query: str) -> bool:
    return _LIST.search(query) is not None


def list_passages(
    query: str,
    found: Sequence[Mapping[str, Any]],
    corpus: Sequence[Mapping[str, Any]],
    today: dt.date,
) -> list[dict[str, Any]]:
    """What a list question needs: a register of the contracts and one clause of each.

    A few best passages can answer "what is the payment term of X", but not
    "which agreements have a payment term of 15 days". The register holds every
    contract with its status, also the ones not in force, so it does not depend
    on how the question says "expired". The clause is the section that the normal
    search found most often; contracts in force come first.
    """
    rows = [r for r in corpus if r.get("contract_number")]
    if not rows:
        return [dict(d) for d in found]
    named = named_suppliers(query, {r["supplier_id"]: str(r["supplier_name"]) for r in rows})
    ids = _narrowed(query, [r for r in rows if not named or r["supplier_id"] in named])
    rows = [r for r in rows if r["contract_id"] in ids]
    sections = [
        (d.get("section_title"), d["contract_type"])
        for d in found
        if d.get("contract_type") and not str(d.get("section")).startswith(("0", "EX"))
    ]
    clause = max(sections, key=sections.count) if sections else None
    passages = [r for r in rows if (r.get("section_title"), r.get("contract_type")) == clause]
    passages.sort(key=lambda r: not in_force(r, today))
    return [_register(rows, passages, today), *(dict(r) for r in passages[:_MAX_LIST_PASSAGES])]


def _register(
    rows: Sequence[Mapping[str, Any]], passages: Sequence[Mapping[str, Any]], today: dt.date
) -> dict[str, Any]:
    contracts = {r["contract_number"]: r for r in rows}
    lines = [
        f"Contract No.: {number}, {_TYPE_NAMES.get(str(r['contract_type']), 'contract')}, "
        f"{r['supplier_name']}, {r['subject']}, {r['effective_date']} to {r['expiry_date']}. "
        f"{status_text(r, today)}"
        for number, r in sorted(contracts.items())
    ]
    for applies, words in ((True, "in force"), (False, "not in force")):
        total = sum(in_force(r, today) == applies for r in contracts.values())
        lines.append(f"Contracts {words}: {total}.")
        having = [str(p["contract_number"]) for p in passages if in_force(p, today) == applies]
        if having:
            numbers = sorted(set(having))
            lines.append(
                f"Contracts {words} with a section \"{passages[0]['section_title']}\": "
                f"{len(numbers)} ({', '.join(numbers)})."
            )
    return {
        "id": REGISTER_ID,
        "contract_id": None,
        "label": f"Contract register, {len(contracts)} contracts, from the contract records.",
        "chunk_text": "\n".join(lines),
    }
