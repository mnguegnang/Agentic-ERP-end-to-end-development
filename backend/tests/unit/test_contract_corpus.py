"""The synthetic contracts, their answer key and the way they are split and seeded."""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from app.db.contract_corpus import (
    AMENDMENT,
    AS_OF,
    CORPUS,
    STABLE_UNTIL,
    SUPPLY,
    ContractSpec,
    SupplyTerms,
    amendments_of,
    current_terms,
    in_force,
)
from app.db.contract_text import render
from app.evals.answer_match import states_value
from app.evals.contract_questions import (
    CONTRACT_EVAL_SET_PATH,
    SUPPLY_KINDS,
    build,
    to_jsonl,
)
from app.rag.chunker import MAX_SECTION_WORDS, split_contract
from scripts import seed_contracts
from scripts.seed_adventureworks import _INIT_SQL, SUPPLIERS, _split_sql

_FILES = Path(__file__).parents[3] / "data" / "contracts"
_SUPPLY = [c for c in CORPUS if c.contract_type == SUPPLY]


def _text(spec: ContractSpec) -> str:
    supplier = SUPPLIERS[spec.supplier_idx]
    return render(spec, supplier["name"], supplier["account_number"])


_PASSAGES = {(c.number, p.section): p.text for c in CORPUS for p in split_contract(_text(c))}


# ── corpus ─────────────────────────────────────────────────────────────────


def test_mix_of_contract_types_and_states() -> None:
    kinds = Counter(c.contract_type for c in CORPUS)
    assert kinds == {"supply": 44, "nda": 14, "quality": 10, "amendment": 32}
    assert sum(in_force(c) for c in _SUPPLY) == 25
    assert sum(c.expiry < AS_OF for c in _SUPPLY) == 14
    assert {c.supplier_idx for c in _SUPPLY if in_force(c)} == set(range(len(SUPPLIERS)))


def test_no_contract_changes_status_while_the_answer_key_is_valid() -> None:
    for spec in CORPUS:
        assert in_force(spec, on=AS_OF) == in_force(spec, on=STABLE_UNTIL), spec.number


def test_agreements_of_one_supplier_differ_in_every_term() -> None:
    """Otherwise an answer from the wrong agreement would still look right."""
    names = [k.name for k in SUPPLY_KINDS if k.name != "renewal_notice_days"]
    for idx in range(10):
        own = [c.terms for c in _SUPPLY if c.supplier_idx == idx]
        for name in names:
            assert len({getattr(t, name) for t in own}) > 1, (idx, name)


def test_amendments_change_the_value_they_replace() -> None:
    superseded = 0
    for agreement in _SUPPLY:
        assert isinstance(agreement.terms, SupplyTerms)
        value: dict[str, object] = {}
        for change in amendments_of(agreement.number):
            if not change.changed_field:
                continue
            before = value.get(change.changed_field, getattr(agreement.terms, change.changed_field))
            superseded += change.changed_field in value
            assert change.new_value != before, change.number
            value[change.changed_field] = change.new_value
        for name, latest in value.items():
            assert getattr(current_terms(agreement), name) == latest
    assert superseded == 6


def test_terms_on_a_past_date_ignore_later_amendments() -> None:
    agreement = next(c for c in _SUPPLY if len(amendments_of(c.number)) == 2)
    first, second = amendments_of(agreement.number)
    assert current_terms(agreement, on=agreement.effective) == agreement.terms
    assert amendments_of(agreement.number, on=first.effective) == [first]
    assert second.effective > first.effective


def test_contract_files_are_the_rendered_corpus() -> None:
    assert {p.name for p in _FILES.glob("*.txt")} == {c.file_name for c in CORPUS}
    for spec in CORPUS:
        assert (_FILES / spec.file_name).read_text(encoding="utf-8") == _text(spec), spec.number


# ── answer key ─────────────────────────────────────────────────────────────


def test_question_file_is_the_generator_output() -> None:
    assert CONTRACT_EVAL_SET_PATH.read_text(encoding="utf-8") == to_jsonl(build(SUPPLIERS))


def test_question_mix() -> None:
    questions = build(SUPPLIERS)
    assert Counter(q["category"] for q in questions) == {
        "single": 50,
        "version": 25,
        "unanswerable": 25,
        "comparison": 20,
        "paraphrase": 15,
        "list": 15,
    }
    assert len({q["query"] for q in questions}) == 150


def test_every_expected_value_is_in_a_gold_passage() -> None:
    checked = 0
    for q in build(SUPPLIERS):
        if q["category"] == "list" or q["expect"] == "not_found":
            continue
        text = "\n".join(_PASSAGES[(number, section)] for number, section in q["gold"])
        for value in q["expected"]:
            assert states_value(text, value), (q["id"], value, text)
            checked += 1
    assert checked >= 110


def test_questions_without_an_answer_have_none_in_the_contract() -> None:
    absent = {"warranty_months": "13", "late_penalty": "6"}
    seen = 0
    for q in build(SUPPLIERS):
        if q["category"] != "unanswerable" or q["kind"] not in absent:
            continue
        spec = next(
            c
            for c in _SUPPLY
            if in_force(c) and f"{SUPPLIERS[c.supplier_idx]['name']} for {c.subject}" in q["query"]
        )
        assert (spec.number, absent[q["kind"]]) not in _PASSAGES
        assert all(a.changed_field != q["kind"] for a in amendments_of(spec.number))
        seen += 1
    assert seen == 15


# ── splitting ──────────────────────────────────────────────────────────────


def test_every_section_is_one_passage() -> None:
    passages = split_contract(_text(CORPUS[0]))
    sections = [p.section for p in passages]
    assert sections[0] == "0" and sections[-1] == "EXHIBIT B"
    assert len(sections) == len(set(sections)), "a section was split"
    payment = next(p for p in passages if p.section == "4")
    assert payment.title == "Payment terms"
    assert payment.text.startswith("SECTION 4 — PAYMENT TERMS 4.1")
    assert "4.4" in payment.text and "SECTION 5" not in payment.text


@pytest.mark.parametrize("seed", range(40))
def test_splitting_loses_nothing_and_respects_the_limit(seed: int) -> None:
    rng = random.Random(seed)
    lengths = [rng.choice([1, 295, 296, 297, 300, rng.randint(1, 900)]) for _ in range(4)]
    text = "\n".join(
        f"SECTION {n} — PART\n" + " ".join(f"w{n}_{i}" for i in range(size))
        for n, size in enumerate(lengths, start=1)
    )
    passages = split_contract(text)
    words = [w for p in passages for w in p.text.split()]
    assert set(words) == set(text.split())
    assert max(len(p.text.split()) for p in passages) <= MAX_SECTION_WORDS
    for p in passages:  # never words of two sections in one passage
        assert {w.split("_")[0] for w in p.text.split() if "_" in w} <= {f"w{p.section}"}


def test_text_without_headings_is_kept() -> None:
    (only,) = split_contract("Payment is due in 30 days.")
    assert (only.section, only.text) == ("0", "Payment is due in 30 days.")


# ── seeding ────────────────────────────────────────────────────────────────


def test_semicolon_in_a_sql_comment_does_not_cut_the_statement() -> None:
    assert _split_sql("CREATE TABLE t ( -- a; b\n x INT\n);\nSELECT 1;") == [
        "CREATE TABLE t ( \n x INT\n)",
        "SELECT 1",
    ]
    assert all(s.count("(") == s.count(")") for s in _split_sql(_INIT_SQL.read_text("utf-8")))


def _contract_row(spec: ContractSpec) -> dict:
    supplier = SUPPLIERS[spec.supplier_idx]
    return {
        "contract_id": spec.index,
        "contract_number": spec.number,
        "contract_type": spec.contract_type,
        "subject": spec.subject,
        "supplier_id": spec.supplier_idx + 1,
        "effective_date": spec.effective,
        "expiry_date": spec.expiry,
        "parent_number": spec.parent,
        "supplier_name": supplier["name"],
        "account_number": supplier["account_number"],
    }


class _Store:
    """Answers the seeder's three kinds of query from a dict of stored hashes."""

    def __init__(self) -> None:
        self.hashes: dict[int, list[str]] = {}
        self.deleted: list[int] = []

    async def fetch(self, sql: str, *args: object) -> list[dict]:
        if "embedded_sha256" in sql:
            return [{"embedded_sha256": h} for h in self.hashes.get(args[0], [])]  # type: ignore[call-overload]
        return [_contract_row(c) for c in CORPUS]

    async def execute(self, sql: str, *args: object) -> None:
        if sql.lstrip().startswith("DELETE"):
            self.deleted.append(args[0])  # type: ignore[arg-type]
            self.hashes[args[0]] = []  # type: ignore[index]
        elif "INSERT" in sql:
            self.hashes[args[1]].append(args[7])  # type: ignore[index,arg-type]

    def transaction(self) -> MagicMock:
        return MagicMock(__aenter__=AsyncMock(), __aexit__=AsyncMock(return_value=False))


@pytest.mark.asyncio
async def test_seeding_again_embeds_only_what_changed(tmp_path: Path) -> None:
    store = _Store()
    embed = MagicMock(side_effect=lambda texts: [[0.0] * 3 for _ in texts])
    with (
        patch.object(seed_contracts, "_CONTRACTS_DIR", tmp_path),
        patch.object(seed_contracts, "embed_batch", embed),
    ):
        await seed_contracts._seed(store)  # type: ignore[arg-type]
        assert embed.call_count == 100
        assert len(seed_contracts.load_vector_cache(tmp_path / "embeddings.npz")) == len(_PASSAGES)
        embedded = embed.call_args_list[0].args[0]
        assert all(CORPUS[0].number in text for text in embedded), "a passage has no label"

        embed.reset_mock()
        await seed_contracts._seed(store)  # type: ignore[arg-type]
        assert embed.call_count == 0

        store.hashes[7][2] = "text changed"
        store.deleted.clear()
        await seed_contracts._seed(store)  # type: ignore[arg-type]
        assert store.deleted == [7]

        # A new database: everything is written again, from the stored vectors.
        embed.reset_mock()
        empty = _Store()
        await seed_contracts._seed(empty)  # type: ignore[arg-type]
        assert embed.call_count == 0 and len(empty.hashes) == 100


def test_the_stored_vectors_cover_the_whole_corpus() -> None:
    cache = seed_contracts.load_vector_cache()
    rows = [r for c in CORPUS for r in seed_contracts.passage_rows(_contract_row(c), _text(c))]
    assert {r["sha"] for r in rows} == set(cache)
    norms = np.linalg.norm(np.array(list(cache.values())), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_vectors_of_another_model_are_not_used(tmp_path: Path) -> None:
    path = tmp_path / "embeddings.npz"
    seed_contracts.save_vector_cache({"a": np.ones(3, np.float32)}, path)
    assert list(seed_contracts.load_vector_cache(path)) == ["a"]
    with patch.object(seed_contracts, "EMBEDDING_MODEL", "other"):
        assert seed_contracts.load_vector_cache(path) == {}


@pytest.mark.asyncio
async def test_seeding_stops_when_the_contract_records_are_missing() -> None:
    conn = MagicMock(fetch=AsyncMock(return_value=[]))
    with pytest.raises(RuntimeError, match="100 contracts are not in the database"):
        await seed_contracts._seed(conn)


def test_amendments_start_after_their_agreement() -> None:
    by_number = {c.number: c for c in CORPUS}
    for a in (c for c in CORPUS if c.contract_type == AMENDMENT):
        parent = by_number[a.parent or ""]
        assert parent.effective < a.effective <= AS_OF < a.expiry
        assert parent.index < a.index, "the seeder needs the agreement first"
    assert dt.date(2026, 12, 26) == AS_OF
