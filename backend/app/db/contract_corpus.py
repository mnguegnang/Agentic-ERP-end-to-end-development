"""The synthetic contract corpus: 100 documents described by a table of terms.

44 supply agreements, 14 non-disclosure agreements, 10 quality agreements and
32 amendments for the 14 seeded suppliers. Everything is drawn once from a fixed
seed, so the corpus is reproducible and the table is also the answer key of the
contract questions (``app.evals.contract_questions``).

Terms vary on purpose. With one set of terms in every contract, an answer taken
from the wrong contract looks right (private_docs/project-logs/Project_Notes.md, CC01).

Dates are chosen so that no contract changes status between ``AS_OF`` and
``STABLE_UNTIL``: the answer key does not go stale during that time.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field, replace
from typing import Any

SUPPLY, NDA, QUALITY, AMENDMENT = "supply", "nda", "quality", "amendment"

AS_OF = dt.date(2026, 12, 26)
STABLE_UNTIL = dt.date(2027, 12, 31)
_SEED = 20261226


@dataclass(frozen=True)
class SupplyTerms:
    """Values that differ between supply agreements; None means the clause is absent."""

    payment_days: int = 30
    late_interest_pct: float = 1.5
    dispute_days: int = 10
    price_cap_pct: float = 3
    renewal_notice_days: int | None = 90
    discount: tuple[int, int] = (4, 1_000_000)
    traceability_years: int = 5
    inspection_days: int = 15
    audits_per_year: int = 2
    replacement_days: int = 30
    liability_months: int = 12
    termination_days: int = 90
    cure_days: int = 30
    warranty_months: int | None = None
    late_penalty: tuple[float, int] | None = None  # (% per week, maximum %)
    fm_variant: int = 0
    wording: int = 0


@dataclass(frozen=True)
class NdaTerms:
    confidentiality_years: int
    return_days: int
    notice_days: int
    wording: int = 0


@dataclass(frozen=True)
class QualityTerms:
    max_ppm: int
    report_days: int
    alert_hours: int
    record_years: int
    change_notice_days: int
    wording: int = 0


@dataclass(frozen=True)
class ContractSpec:
    index: int  # 1..100, names the text file
    number: str
    contract_type: str
    supplier_idx: int  # index into seed_adventureworks.SUPPLIERS
    subject: str
    effective: dt.date
    expiry: dt.date
    terms: SupplyTerms | NdaTerms | QualityTerms | None = None
    terminated_on: dt.date | None = None
    parent: str | None = None
    #: Amendment only: the changed ``SupplyTerms`` field and its new value.
    changed_field: str | None = None
    new_value: float | int | None = None
    admin_change: str | None = None

    @property
    def file_name(self) -> str:
        return f"contract_{self.index:02d}.txt"


# Value tables: the first value is the common one, the last two are rare.
_WEIGHTS = (10, 4, 4, 1, 1)
_VALUES: dict[str, tuple] = {
    "payment_days": (30, 45, 60, 15, 90),
    "late_interest_pct": (1.5, 1.0, 2.0, 0.8, 1.25),
    "dispute_days": (10, 5, 15, 7, 20),
    "price_cap_pct": (3, 2, 4, 5, 2.5),
    "renewal_notice_days": (90, 60, 30, 120, 180),
    "discount": ((4, 1_000_000), (3, 750_000), (5, 2_000_000), (6, 1_500_000), (2, 250_000)),
    "traceability_years": (5, 7, 10, 3, 15),
    "inspection_days": (15, 10, 20, 5, 30),
    "audits_per_year": (2, 1, 3, 4, 6),
    "replacement_days": (30, 15, 20, 45, 10),
    "liability_months": (12, 24, 6, 18, 36),
    "termination_days": (90, 60, 120, 30, 180),
    "cure_days": (30, 45, 20, 10, 60),
    "warranty_months": (24, 12, 36, 18, 60),
    "late_penalty": ((0.5, 5), (1.0, 10), (0.75, 8), (2.0, 12), (0.25, 3)),
}
_NO_WARRANTY, _NO_PENALTY = 0.4, 0.5

#: Section of a supply agreement that states each amendable term.
SECTION_OF = {
    "price_cap_pct": 3,
    "discount": 3,
    "payment_days": 4,
    "late_interest_pct": 4,
    "dispute_days": 4,
    "late_penalty": 6,
    "traceability_years": 10,
    "inspection_days": 11,
    "audits_per_year": 11,
    "replacement_days": 12,
    "warranty_months": 13,
    "liability_months": 14,
    "termination_days": 16,
    "cure_days": 16,
    "renewal_notice_days": 2,
}

# Subjects of the supply agreements, main product line first (see SUPPLIER_PROVIDES).
_SUBJECTS: tuple[tuple[str, ...], ...] = (
    ("electronic gear control units", "e-drive motor modules", "spare parts and repairs"),
    ("ball bearing assemblies", "bearing grease and seals", "prototype bearings"),
    ("aluminum frame tube sets", "steel chainrings", "machining services"),
    ("handlebar grips", "polymer cable guides", "injection mould tooling"),
    ("hydraulic brake assemblies", "brake pads", "workshop consumables"),
    ("printed circuit boards", "wiring harnesses"),
    ("steel bar stock", "heat treatment services"),
    ("polymer granulate", "colour masterbatch"),
    ("all-terrain tires", "inner tubes"),
    ("carbon fiber forks", "composite seat posts"),
    ("iron ore fines",),
    ("aluminum billets",),
    ("natural rubber sheets",),
    ("motor control chips",),
)
SUPPLIER_COUNT = len(_SUBJECTS)

_ADMIN_CHANGES = (
    "The address for notices to the Buyer is replaced by: Adventure Works Cycles, Inc., "
    "Procurement Department, 1 Microsoft Way, Redmond, WA 98052, USA.",
    "Purchase Orders and invoices under the Principal Agreement are exchanged electronically "
    "through the Buyer's supplier portal. Paper copies are no longer required.",
    "The parties add a quarterly business review, held by video conference, to the "
    "administration of the Principal Agreement.",
)


def _pick(rng: random.Random, name: str) -> object:
    return rng.choices(_VALUES[name], _WEIGHTS)[0]


def _draw_terms(rng: random.Random, *, renews: bool) -> SupplyTerms:
    drawn: dict = {name: _pick(rng, name) for name in _VALUES}
    if not renews:
        drawn["renewal_notice_days"] = None
    if rng.random() < _NO_WARRANTY:
        drawn["warranty_months"] = None
    if rng.random() < _NO_PENALTY:
        drawn["late_penalty"] = None
    return SupplyTerms(**drawn, fm_variant=rng.randrange(5), wording=rng.randrange(3))


def _terms_for_supplier(rng: random.Random, renews: list[bool]) -> list[SupplyTerms]:
    """One set of terms per agreement; no term is the same in all of them.

    A term shared by all agreements of a supplier would hide an answer taken
    from the wrong one. The first two agreements are successive versions of the
    same subject and differ in payment, price cap and termination notice.
    """
    versioned = ("payment_days", "price_cap_pct", "termination_days")
    while True:
        drawn = [_draw_terms(rng, renews=r) for r in renews]
        if len(drawn) == 1:
            return drawn
        varied = all(
            len({getattr(t, name) for t in drawn}) > 1
            for name in _VALUES
            if name != "renewal_notice_days"
        )
        if varied and all(getattr(drawn[0], n) != getattr(drawn[1], n) for n in versioned):
            return drawn


def _date(year: int, rng: random.Random) -> dt.date:
    return dt.date(year, rng.randint(1, 12), 1)


@dataclass
class _Draft:
    supplier_idx: int
    subject: str
    effective: dt.date
    expiry: dt.date
    renews: bool
    terminated_on: dt.date | None = None
    main: bool = False  # the supplier's agreement in force for its main subject
    terms: SupplyTerms = field(default_factory=SupplyTerms)


def _supplier_drafts(idx: int, rng: random.Random) -> list[_Draft]:
    """Agreements of one supplier: old main version, main, then the others."""
    subjects = _SUBJECTS[idx]
    start = _date(2024, rng)
    main = _Draft(idx, subjects[0], start, dt.date(2029, 6, 30), renews=True, main=True)
    if idx >= 10:
        return [main]
    day = dt.timedelta(days=1)
    old = _Draft(idx, subjects[0], _date(2021, rng), start - day, renews=False)
    second = _Draft(idx, subjects[1], _date(2025, rng), dt.date(2028, 12, 31), renews=True)
    if idx >= 6:  # suppliers 7-10: the second subject has lapsed
        return [
            old,
            main,
            replace(second, effective=_date(2022, rng), expiry=dt.date(2025, 6, 30), renews=False),
        ]
    if idx == 5:
        return [old, main, second]
    if idx < 3:  # one terminated agreement next to three in force
        ended = dt.date(2025, rng.randint(3, 11), 28)
        third = _Draft(idx, subjects[2], _date(2026, rng), dt.date(2028, 9, 30), renews=True)
        if third.effective > AS_OF:
            third.effective = dt.date(2026, 2, 1)
        # The terminated agreement covered the subject that `third` covers now.
        stopped = _Draft(
            idx, subjects[2], _date(2023, rng), dt.date(2028, 3, 31), False, terminated_on=ended
        )
        return [old, main, second, third, stopped]
    # one signed agreement that starts after STABLE_UNTIL
    second.expiry, second.renews = STABLE_UNTIL, False
    third = _Draft(idx, subjects[2], dt.date(2025, 4, 1), dt.date(2028, 9, 30), renews=True)
    following = _Draft(idx, subjects[1], dt.date(2028, 1, 1), dt.date(2030, 12, 31), renews=True)
    return [old, main, second, third, following]


def _amended_values(
    rng: random.Random, terms: SupplyTerms, name: str, count: int
) -> list[float | int]:
    """``count`` new values for one term, each different from the one before."""
    values: list = []
    current = getattr(terms, name)
    for _ in range(count):
        current = rng.choice([v for v in _VALUES[name] if v != current and v not in values])
        values.append(current)
    return values


def _build() -> tuple[ContractSpec, ...]:
    rng = random.Random(_SEED)  # nosec B311 - reproducible sample data, not security
    drafts: list[_Draft] = []
    for idx in range(SUPPLIER_COUNT):
        mine = _supplier_drafts(idx, rng)
        for draft, terms in zip(mine, _terms_for_supplier(rng, [d.renews for d in mine])):
            draft.terms = terms
        drafts += mine
    drafts.sort(key=lambda d: (d.effective, d.supplier_idx, d.subject))

    out: list[ContractSpec] = []

    def add(number: str, contract_type: str, supplier_idx: int, subject: str, **kw) -> ContractSpec:
        spec = ContractSpec(len(out) + 1, number, contract_type, supplier_idx, subject, **kw)
        out.append(spec)
        return spec

    in_force: dict[int, list[ContractSpec]] = {i: [] for i in range(SUPPLIER_COUNT)}
    for n, d in enumerate(drafts, start=1):
        spec = add(
            f"SA-{n:03d}",
            SUPPLY,
            d.supplier_idx,
            d.subject,
            effective=d.effective,
            expiry=d.expiry,
            terms=d.terms,
            terminated_on=d.terminated_on,
        )
        if d.effective <= AS_OF <= d.expiry and d.terminated_on is None:
            in_force[d.supplier_idx].insert(0 if d.main else 99, spec)

    for idx in range(SUPPLIER_COUNT):
        add(
            f"NDA-{idx + 1:03d}",
            NDA,
            idx,
            "confidential information",
            effective=_date(2023, rng),
            expiry=dt.date(2029, 12, 31),
            terms=NdaTerms(
                rng.choices((5, 3, 7, 10, 2), _WEIGHTS)[0],
                rng.choices((30, 14, 45, 10, 60), _WEIGHTS)[0],
                rng.choices((60, 30, 90, 15, 120), _WEIGHTS)[0],
                rng.randrange(3),
            ),
        )
    for idx in range(10):
        add(
            f"QA-{idx + 1:03d}",
            QUALITY,
            idx,
            "quality assurance",
            effective=_date(2024, rng),
            expiry=dt.date(2029, 12, 31),
            terms=QualityTerms(
                rng.choices((500, 250, 1000, 100, 50), _WEIGHTS)[0],
                rng.choices((10, 14, 20, 5, 30), _WEIGHTS)[0],
                rng.choices((24, 48, 72, 12, 96), _WEIGHTS)[0],
                rng.choices((10, 12, 15, 8, 20), _WEIGHTS)[0],
                rng.choices((90, 60, 120, 180, 45), _WEIGHTS)[0],
                rng.randrange(3),
            ),
        )

    def amend(parent: ContractSpec, seq: int, when: dt.date, **kw) -> None:
        add(
            f"{parent.number}-A{seq}",
            AMENDMENT,
            parent.supplier_idx,
            parent.subject,
            effective=when,
            expiry=parent.expiry,
            parent=parent.number,
            **kw,
        )

    def terms_of(spec: ContractSpec) -> SupplyTerms:
        assert isinstance(spec.terms, SupplyTerms)  # nosec B101 - narrows the type
        return spec.terms

    for idx in range(12):
        main = in_force[idx][0]
        if idx < 6:  # payment terms changed twice: the first change is superseded
            first, second = _amended_values(rng, terms_of(main), "payment_days", 2)
            amend(main, 1, dt.date(2025, 7, 1), changed_field="payment_days", new_value=first)
            amend(main, 2, dt.date(2026, 5, 1), changed_field="payment_days", new_value=second)
        if idx < 5:
            other, third = in_force[idx][1], in_force[idx][2]
            name = ("liability_months", "termination_days", "replacement_days")[idx % 3]
            value = _amended_values(rng, terms_of(other), name, 1)[0]
            amend(other, 1, dt.date(2026, 6, 1), changed_field=name, new_value=value)
            amend(third, 1, dt.date(2026, 9, 1), admin_change=_ADMIN_CHANGES[idx % 3])
        elif 6 <= idx < 10:
            name = ("price_cap_pct", "termination_days", "liability_months", "price_cap_pct")[
                idx - 6
            ]
            value = _amended_values(rng, terms_of(main), name, 1)[0]
            amend(main, 1, dt.date(2026, 3, 1), changed_field=name, new_value=value)
            amend(main, 2, dt.date(2026, 8, 1), admin_change=_ADMIN_CHANGES[idx % 3])
        elif idx >= 10:
            amend(main, 1, dt.date(2026, 4, 1), admin_change=_ADMIN_CHANGES[idx % 3])
    return tuple(out)


CORPUS: tuple[ContractSpec, ...] = _build()
BY_NUMBER: dict[str, ContractSpec] = {c.number: c for c in CORPUS}


def amendments_of(number: str, *, on: dt.date = AS_OF) -> list[ContractSpec]:
    """Amendments of an agreement that had taken effect by ``on``, oldest first."""
    found = [c for c in CORPUS if c.parent == number and c.effective <= on]
    return sorted(found, key=lambda c: c.effective)


def current_terms(spec: ContractSpec, *, on: dt.date = AS_OF) -> SupplyTerms:
    """Terms of a supply agreement after the amendments in effect on a date."""
    if not isinstance(spec.terms, SupplyTerms):
        raise TypeError(f"{spec.number} is not a supply agreement")
    terms = spec.terms
    for change in amendments_of(spec.number, on=on):
        if change.changed_field:
            changed: dict[str, Any] = {change.changed_field: change.new_value}
            terms = replace(terms, **changed)
    return terms


def in_force(spec: ContractSpec, *, on: dt.date = AS_OF) -> bool:
    ended = spec.terminated_on is not None and spec.terminated_on <= on
    return spec.effective <= on <= spec.expiry and not ended
