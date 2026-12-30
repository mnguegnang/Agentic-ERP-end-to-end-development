"""150 contract questions with known answers, derived from the table of terms.

``build()`` is deterministic. ``backend/evals/contract_eval_set.jsonl`` is its
output, kept in git so that a run can name the exact file it used;
``tests/unit/test_contract_questions.py`` fails when the two differ.

Each question carries the values a right answer must state (``expected``) and
the passages that contain them (``gold``: contract number and section). The
values come from ``contract_corpus``, not from a model or from the search.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.db.contract_corpus import (
    AMENDMENT,
    AS_OF,
    CORPUS,
    NDA,
    QUALITY,
    SECTION_OF,
    SUPPLY,
    ContractSpec,
    NdaTerms,
    SupplyTerms,
    amendments_of,
    current_terms,
    in_force,
)
from app.db.contract_text import governing_law_of, incoterm_of

CONTRACT_EVAL_SET_PATH = Path(__file__).resolve().parents[2] / "evals" / "contract_eval_set.jsonl"
_SEED = 150


@dataclass(frozen=True)
class Kind:
    """One kind of fact in a contract and three ways to ask for it."""

    name: str
    section: str
    value: Callable[[Any], Sequence[object]]
    ask: str
    past: str
    paraphrase: str


def _k(
    name: str, ask: str, past: str, paraphrase: str, value: Callable[[Any], Sequence[object]]
) -> Kind:
    return Kind(name, str(SECTION_OF[name]), value, ask, past, paraphrase)


# {c} is the contract, for example "our agreement with X for ball bearings".
SUPPLY_KINDS: tuple[Kind, ...] = (
    _k(
        "payment_days",
        "What is the payment term in {c}?",
        "What was the payment term in {c}?",
        "Accounting asks when a bill must be settled under {c}. How many days do we have?",
        lambda t: [t.payment_days],
    ),
    _k(
        "late_interest_pct",
        "What interest applies to late payments under {c}?",
        "What interest applied to late payments under {c}?",
        "We paid too late. How much extra per month can be charged under {c}?",
        lambda t: [t.late_interest_pct],
    ),
    _k(
        "dispute_days",
        "How many business days do we have to dispute an invoice under {c}?",
        "How many business days did we have to dispute an invoice under {c}?",
        "A bill looks wrong. How quickly must we object under {c}?",
        lambda t: [t.dispute_days],
    ),
    _k(
        "price_cap_pct",
        "What is the maximum annual price increase in {c}?",
        "What was the maximum annual price increase in {c}?",
        "How much more expensive can things get each year under {c}?",
        lambda t: [t.price_cap_pct],
    ),
    _k(
        "discount",
        "Which volume discount do we get under {c}, and from what annual spend?",
        "Which volume discount did we get under {c}, and from what annual spend?",
        "Do we save money by ordering more under {c}? From what yearly amount and how much?",
        lambda t: list(t.discount),
    ),
    _k(
        "traceability_years",
        "For how many years must batch traceability be kept under {c}?",
        "For how many years did batch traceability have to be kept under {c}?",
        "How far back can a delivered lot be traced under {c}?",
        lambda t: [t.traceability_years],
    ),
    _k(
        "inspection_days",
        "Within how many business days may we inspect delivered goods under {c}?",
        "Within how many business days could we inspect delivered goods under {c}?",
        "How long after a delivery can we still check the parts under {c}?",
        lambda t: [t.inspection_days],
    ),
    _k(
        "audits_per_year",
        "How many times per year may we audit the supplier under {c}?",
        "How many times per year could we audit the supplier under {c}?",
        "How often can our quality team visit the factory under {c}?",
        lambda t: [t.audits_per_year],
    ),
    _k(
        "replacement_days",
        "How many days does the supplier have to replace rejected goods under {c}?",
        "How many days did the supplier have to replace rejected goods under {c}?",
        "We sent bad parts back. When must new ones arrive under {c}?",
        lambda t: [t.replacement_days],
    ),
    _k(
        "liability_months",
        "The liability cap in {c} covers the payments of how many months?",
        "The liability cap in {c} covered the payments of how many months?",
        "If something goes badly wrong, what is the most each side has to pay under {c}?",
        lambda t: [t.liability_months],
    ),
    _k(
        "termination_days",
        "What is the notice period to terminate {c} for convenience?",
        "What was the notice period to terminate {c} for convenience?",
        "We want to leave without giving a reason. How early must we say so under {c}?",
        lambda t: [t.termination_days],
    ),
    _k(
        "cure_days",
        "How many days does a party have to cure a material breach under {c}?",
        "How many days did a party have to cure a material breach under {c}?",
        "After a serious violation, how long is there to put things right under {c}?",
        lambda t: [t.cure_days],
    ),
    _k(
        "warranty_months",
        "How long is the warranty period in {c}?",
        "How long was the warranty period in {c}?",
        "A part broke in normal use. For how long are we covered under {c}?",
        lambda t: [t.warranty_months],
    ),
    _k(
        "late_penalty",
        "What is the penalty per week for late delivery under {c}, and its maximum?",
        "What was the penalty per week for late delivery under {c}, and its maximum?",
        "What do we get back when a shipment arrives weeks late under {c}?",
        lambda t: list(t.late_penalty),
    ),
    _k(
        "renewal_notice_days",
        "How many days before the end must we object to the automatic renewal of {c}?",
        "",
        "By when must we speak up so that {c} does not simply go on for another year?",
        lambda t: [t.renewal_notice_days],
    ),
)
_BY_NAME = {k.name: k for k in SUPPLY_KINDS}

NDA_KINDS = (
    Kind(
        "confidentiality_years",
        "4",
        lambda t: [t.confidentiality_years],
        "For how many years must confidential information be protected under {c}?",
        "",
        "How long do we have to keep secrets under {c}?",
    ),
    Kind(
        "return_days",
        "5",
        lambda t: [t.return_days],
        "Within how many days must confidential information be returned under {c}?",
        "",
        "They want their drawings back. How fast must we react under {c}?",
    ),
    Kind(
        "nda_notice_days",
        "6",
        lambda t: [t.notice_days],
        "With how many days of notice can {c} be ended early?",
        "",
        "How early must we announce that we want out of {c}?",
    ),
)
QUALITY_KINDS = (
    Kind(
        "max_ppm",
        "2",
        lambda t: [t.max_ppm],
        "What is the maximum defect rate in ppm under {c}?",
        "",
        "How many bad parts per million are acceptable under {c}?",
    ),
    Kind(
        "alert_hours",
        "3",
        lambda t: [t.alert_hours],
        "Within how many hours must suspected defective shipments be reported under {c}?",
        "",
        "How fast must the supplier warn us about a suspicious delivery under {c}?",
    ),
    Kind(
        "report_days",
        "4",
        lambda t: [t.report_days],
        "Within how many business days is the 8D report due under {c}?",
        "",
        "After a complaint, when do we get the root cause report under {c}?",
    ),
    Kind(
        "record_years",
        "5",
        lambda t: [t.record_years],
        "For how many years must inspection records be kept under {c}?",
        "",
        "How long are the test results stored under {c}?",
    ),
    Kind(
        "change_notice_days",
        "6",
        lambda t: [t.change_notice_days],
        "How many days in advance must process changes be announced under {c}?",
        "",
        "The supplier wants to move production. How early must we hear about it under {c}?",
    ),
)

# Topics that no contract of the corpus mentions.
_NEVER_COVERED = (
    "Which cyber insurance must {s} carry?",
    "What is the CO2 reduction target agreed with {s}?",
    "Who is the account manager at {s}?",
    "Which royalty do we pay to {s} per unit?",
    "What minimum wage does {s} guarantee its workers in our contract?",
    "Which exclusivity territory did we grant to {s}?",
    "What is the signing bonus in the contract with {s}?",
    "How many consignment stock pallets must {s} hold for us?",
    "Which exchange rate is fixed in our contract with {s}?",
    "Which software source code does {s} place in escrow?",
)


def _q(
    category: str,
    kind: str,
    query: str,
    expected: Sequence[object],
    gold: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    return {
        "query": query,
        "expected_intent": "contract_query",
        "expect": "answer" if expected else "not_found",
        "category": category,
        "kind": kind,
        "expected": [str(v) for v in expected],
        "gold": [list(g) for g in gold],
    }


def build(suppliers: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The question set. ``suppliers`` is ``seed_adventureworks.SUPPLIERS``."""
    rng = random.Random(_SEED)  # nosec B311 - reproducible sample, not security
    supply = [c for c in CORPUS if c.contract_type == SUPPLY]
    active = [c for c in supply if in_force(c)]
    expired = [c for c in supply if c.expiry < AS_OF]
    others = [c for c in CORPUS if c.contract_type in (NDA, QUALITY)]
    questions: list[dict[str, Any]] = []
    used: set[tuple[str, str]] = set()

    def name(c: ContractSpec) -> str:
        return str(suppliers[c.supplier_idx]["name"])

    def by_words(c: ContractSpec) -> str:
        if c.contract_type == NDA:
            return f"our NDA with {name(c)}"
        if c.contract_type == QUALITY:
            return f"our quality agreement with {name(c)}"
        return f"our agreement with {name(c)} for {c.subject}"

    def terms(c: ContractSpec) -> Any:
        return current_terms(c) if c.contract_type == SUPPLY else c.terms

    def gold(c: ContractSpec, kind: Kind) -> list[tuple[str, str]]:
        """The passage that states the value: the last amendment, else the agreement."""
        changes = [a for a in amendments_of(c.number) if a.changed_field == kind.name]
        return [(changes[-1].number if changes else c.number, kind.section)]

    def covered(c: ContractSpec, kind: Kind) -> bool:
        return getattr(c.terms, kind.name, 0) is not None

    def kinds_of(c: ContractSpec) -> tuple[Kind, ...]:
        if isinstance(c.terms, SupplyTerms):
            return SUPPLY_KINDS
        return NDA_KINDS if isinstance(c.terms, NdaTerms) else QUALITY_KINDS

    def add_facts(category: str, template: str, pool: list[ContractSpec], count: int) -> None:
        """``count`` questions, taking the kinds in turn so that each is covered."""
        kinds = [k for k in dict.fromkeys(k for c in pool for k in kinds_of(c))]
        done = 0
        while done < count:
            kind = kinds[done % len(kinds)]
            fits = [
                c
                for c in pool
                if kind in kinds_of(c)
                and covered(c, kind)
                and (c.number, kind.name) not in used
                and not any(a.changed_field == kind.name for a in amendments_of(c.number))
            ]
            c = rng.choice(fits)
            used.add((c.number, kind.name))
            # Every third question names the contract number instead of the subject.
            where = (
                f"contract {c.number}" if category == "single" and done % 3 == 2 else by_words(c)
            )
            text = getattr(kind, template).format(c=where)
            questions.append(_q(category, kind.name, text, kind.value(terms(c)), gold(c, kind)))
            done += 1

    # 1. One fact in one contract (50), plus dates and clauses that never vary by term.
    add_facts("single", "ask", active + others, 42)
    for c in rng.sample(active, 8):
        row: tuple[str, str, list[object], str]
        account = str(suppliers[c.supplier_idx]["account_number"])
        fact = len(questions) % 3
        if fact == 0:
            row = ("expiry", f"When does {by_words(c)} expire?", [c.expiry], "0")
        elif fact == 1:
            term = incoterm_of(account).split()[0]
            row = ("incoterm", f"Which Incoterm applies in {by_words(c)}?", [term], "5")
        else:
            country = _law_word(governing_law_of(account))
            row = ("governing_law", f"Which law governs {by_words(c)}?", [country], "20")
        questions.append(_q("single", row[0], row[1], row[2], [(c.number, row[3])]))

    # 2. Versions (25): changed by an amendment, before the amendment, expired agreement.
    changed = [
        c for c in CORPUS if c.contract_type == AMENDMENT and c.changed_field and not _replaced(c)
    ]
    for a in changed[:12]:
        parent = _parent(a)
        kind = _BY_NAME[a.changed_field or ""]
        value = kind.value(current_terms(parent))
        text = kind.ask.format(c=by_words(parent))
        questions.append(_q("version", kind.name, text, value, gold(parent, kind)))
    for a in changed[:5]:
        parent = _parent(a)
        kind = _BY_NAME[a.changed_field or ""]
        text = (
            kind.past.format(c=f"contract {parent.number}")[:-1] + ", as originally signed in "
            f"{parent.effective.year}, before any amendment?"
        )
        original = (parent.number, kind.section)
        questions.append(_q("version", kind.name, text, kind.value(parent.terms), [original]))
    for i, c in enumerate(rng.sample(expired, 8)):
        kind = _BY_NAME[("payment_days", "price_cap_pct", "termination_days", "cure_days")[i % 4]]
        year = min(c.effective.year + 1, c.expiry.year)
        text = kind.past.format(c=by_words(c))[:-1] + f" in {year}?"
        questions.append(
            _q("version", kind.name, text, kind.value(c.terms), [(c.number, kind.section)])
        )

    # 3. No answer in the contracts (25): clause missing here, or never covered.
    for clause, count in (("warranty_months", 8), ("late_penalty", 7)):
        missing = [c for c in active if not covered(c, _BY_NAME[clause])]
        for c in rng.sample(missing, count):
            text = _BY_NAME[clause].ask.format(c=by_words(c))
            questions.append(_q("unanswerable", clause, text, [], []))
    for template, supplier in zip(_NEVER_COVERED, rng.sample(list(suppliers), 10)):
        text = template.format(s=supplier["name"])
        questions.append(_q("unanswerable", "never_covered", text, [], []))

    # 4. Two suppliers compared (20).
    for i in range(20):
        pool_type, kinds = [
            (QUALITY, QUALITY_KINDS),
            (NDA, NDA_KINDS),
            (SUPPLY, SUPPLY_KINDS[:12]),
        ][i % 3]
        kind = kinds[(i // 3) % len(kinds)]
        pool = [c for c in CORPUS if c.contract_type == pool_type and in_force(c)]
        while True:
            a, b = rng.sample(pool, 2)
            va, vb = kind.value(terms(a)), kind.value(terms(b))
            if a.supplier_idx != b.supplier_idx and va != vb:
                break
        text = f"Compare {by_words(a)} with {by_words(b)}: " + _lower(
            kind.ask.format(c="each of them")
        )
        questions.append(
            _q("comparison", kind.name, text, [*va, *vb], gold(a, kind) + gold(b, kind))
        )

    # 5. Everyday wording that shares few words with the clause (15).
    add_facts("paraphrase", "paraphrase", active + others, 15)

    # 6. Lists and counts over many contracts (15).
    for idx in range(10):
        own = [c for c in supply if c.supplier_idx == idx]
        old = [c for c in own if not in_force(c) and c.effective <= AS_OF]
        who = suppliers[idx]["name"]
        text = f"Which of our supply agreements with {who} are expired or terminated?"
        questions.append(
            _q("list", "ended", text, [c.number for c in old], [(c.number, "0") for c in old])
        )
    for clause, words in (
        ("warranty_months", "contain a warranty clause"),
        ("late_penalty", "contain a penalty for late delivery"),
    ):
        having = [c for c in active if covered(c, _BY_NAME[clause])]
        text = f"How many of our supply agreements in force {words}?"
        section = str(SECTION_OF[clause])
        questions.append(
            _q("list", clause, text, [len(having)], [(c.number, section) for c in having])
        )
    for days in (15, 45, 60):
        having = [c for c in active if current_terms(c).payment_days == days]
        text = f"Which supply agreements in force have a payment term of {days} days?"
        questions.append(
            _q(
                "list",
                "payment_days",
                text,
                [c.number for c in having],
                [gold(c, _BY_NAME["payment_days"])[0] for c in having],
            )
        )
    return [{"id": f"contract-{i:03d}", **q} for i, q in enumerate(questions, start=1)]


def _lower(text: str) -> str:
    return text[0].lower() + text[1:]


def _law_word(law: str) -> str:
    """The country or state name an answer has to contain."""
    return re.sub(r"^the (?:laws of|State of) ", "", law).split(",")[0].split(" and ")[0]


def _parent(amendment: ContractSpec) -> ContractSpec:
    return next(c for c in CORPUS if c.number == amendment.parent)


def _replaced(amendment: ContractSpec) -> bool:
    later = amendments_of(amendment.parent or "")
    return any(
        a.changed_field == amendment.changed_field and a.effective > amendment.effective
        for a in later
    )


def to_jsonl(questions: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
