"""Duplicate payment detection: generator, policy solver, grader and shortcut policies agree.

The property that makes the reward trustworthy is the same as for the invoice task: the duplicates
planted in a ledger, the written policy (executed by the solver) and the score all say the same
thing. On top of that, every rule of the policy must decide some ledgers and only those: switching
one rule off changes the answer on exactly the ledgers that carry the structure the rule exists
for. That shows each decoy does its job and that nothing in the background matches by accident.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from procurement_gym.money import D
from procurement_gym.tasks.duplicate_payments import (
    DECOY_KINDS,
    DUPLICATE_KINDS,
    Rules,
    generate_case,
    grade,
    invoice_key,
    keys_match,
    reference,
    same_invoice,
    solve,
)
from procurement_gym.tasks.duplicate_payments.generator import DIFFICULTIES
from procurement_gym.tasks.duplicate_payments.prompts import (
    POLICY,
    estimated_tokens,
    single_turn_messages,
)
from procurement_gym.tasks.duplicate_payments.shortcuts import evaluate
from procurement_gym.tasks.duplicate_payments.solver import supplier_ids

SEEDS = range(3000)
TEST_SPLIT = range(20_000_000, 20_001_000)
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cases():
    return [generate_case(seed) for seed in SEEDS]


@pytest.fixture(scope="module")
def answers(cases):
    return {case.seed: solve(case.documents) for case in cases}


def _pairs(duplicates: list[dict]) -> set[tuple[str, str]]:
    return {(d["payment_id"], d["duplicate_of"]) for d in duplicates}


def _has_decoy(case, kind: str, **fields) -> bool:
    return any(
        d["kind"] == kind and all(d.get(k) == v for k, v in fields.items())
        for d in case.labels["decoys"]
    )


def _has_duplicate(case, kind: str) -> bool:
    return any(d["kind"] == kind for d in case.labels["duplicates"])


# ---- rule 2 and rule 3 on keys ----------------------------------------------------------------


@pytest.mark.parametrize(
    "number,key",
    [
        ("INV-004417", "4417"),
        ("4417", "4417"),
        ("00004417", "4417"),
        ("#4417", "4417"),
        ("No. 4417", "4417"),
        ("INV 4417", "4417"),
        ("A-10442", "10442"),
        ("BILL/2026/0417", "20260417"),
        ("inv 0044o7", "44O7"),
        ("INV-0044l7", "44L7"),
        ("INV-000", "INV000"),  # nothing left: the letters-and-digits form
        ("---", ""),
    ],
)
def test_invoice_key(number, key):
    assert invoice_key(number) == key


def test_the_policy_examples_are_what_the_solver_computes():
    examples = re.findall(r'"([^"]+)" -> "([^"]+)"', POLICY)
    assert len(examples) >= 4
    for number, key in examples:
        assert invoice_key(number) == key


@pytest.mark.parametrize(
    "a,b,match",
    [
        ("4417", "4417", True),
        ("4417", "4471", True),  # one adjacent swap
        ("4417", "7414", False),  # a swap, but not of neighbours
        ("4417", "4741", False),  # two moves
        ("4417", "44I7", True),
        ("4417", "44L7", True),
        ("4410", "441O", True),
        ("5582", "SS8Z", True),  # several look-alike positions
        ("4417", "44I8", False),  # a look-alike plus a real difference
        ("44I7", "44L7", False),  # I and L are not look-alikes of each other
        ("4417", "417", False),
        ("4417", "4418", False),
    ],
)
def test_keys_match(a, b, match):
    assert keys_match(a, b) is match
    assert keys_match(b, a) is match


def test_rule_switches_turn_off_their_match():
    assert not keys_match("4417", "4471", Rules(transposition=False))
    assert not keys_match("4417", "44I7", Rules(ocr=False))
    assert keys_match("4417", "4417", Rules(transposition=False, ocr=False))


def test_same_invoice_follows_the_tax_id_not_the_vendor_id(cases):
    case = next(c for c in cases if _has_duplicate(c, "SECOND_VENDOR_RECORD"))
    label = next(d for d in case.labels["duplicates"] if d["kind"] == "SECOND_VENDOR_RECORD")
    by_id = {p["payment_id"]: p for p in case.documents["payments"]}
    repeat, original = by_id[label["payment_id"]], by_id[label["duplicate_of"]]
    assert repeat["vendor_id"] != original["vendor_id"]
    assert same_invoice(repeat, original, supplier_ids(case.documents))
    no_tax_id = Rules(tax_id=False)
    assert not same_invoice(repeat, original, supplier_ids(case.documents, no_tax_id), no_tax_id)


# ---- generator and solver agree ---------------------------------------------------------------


def test_solver_reproduces_every_planted_duplicate(cases, answers):
    mismatches = []
    for case in cases:
        answer = answers[case.seed]
        planted = _pairs(case.labels["duplicates"])
        amounts = {p["payment_id"]: D(p["amount"]) for p in case.documents["payments"]}
        recoverable = sum((amounts[pid] for pid, _ in planted), D(0))
        if _pairs(answer["duplicates"]) != planted or D(answer["total_recoverable"]) != recoverable:
            mismatches.append((case.seed, sorted(planted), answer))
    assert not mismatches, f"{len(mismatches)} disagreements, first: {mismatches[:2]}"


def test_every_invoice_number_prints_its_planted_key(cases):
    for case in cases:
        keys = case.labels["invoice_keys"]
        for p in case.documents["payments"]:
            if p["document_type"] == "INVOICE":
                assert invoice_key(p["invoice_number"]) == keys[p["payment_id"]], case.seed


BROKEN_SOLVERS = {
    "no credit notes": (Rules(credit_notes=False), lambda c: _has_decoy(c, "CREDIT_AND_REBILL")),
    "no amount check": (
        Rules(amount=False),
        lambda c: _has_decoy(c, "SEQUENTIAL_TRANSPOSITION"),
    ),
    "vendor_id only": (Rules(tax_id=False), lambda c: _has_duplicate(c, "SECOND_VENDOR_RECORD")),
    "no transpositions": (
        Rules(transposition=False),
        lambda c: _has_duplicate(c, "TRANSPOSED_NUMBER"),
    ),
    "no OCR look-alikes": (Rules(ocr=False), lambda c: _has_duplicate(c, "OCR_MISREAD")),
    "any supplier": (
        Rules(supplier=False),
        lambda c: (
            _has_decoy(c, "SIMILAR_NAME_OTHER_SUPPLIER")
            or _has_decoy(c, "SAME_NUMBER_OTHER_SUPPLIER", same_amount=True)
        ),
    ),
}


@pytest.mark.parametrize("name", list(BROKEN_SOLVERS))
def test_dropping_a_rule_changes_exactly_the_ledgers_that_need_it(name, cases, answers):
    """A solver missing one rule must disagree on every ledger carrying that rule's structure and
    on no other. Extra disagreements would mean background payments match by accident; missing
    ones would mean the planted structure does not exercise the rule. (Half the seeds, for speed;
    all 3,000 agree as well.)"""
    rules, needs_rule = BROKEN_SOLVERS[name]
    sample = cases[:1500]
    changed = {c.seed for c in sample if solve(c.documents, rules) != answers[c.seed]}
    carriers = {c.seed for c in sample if needs_rule(c)}
    assert len(carriers) >= 300, name
    assert changed == carriers, (
        f"{name}: changed but not carrying {sorted(changed - carriers)[:5]}, "
        f"carrying but unchanged {sorted(carriers - changed)[:5]}"
    )


# ---- the generated population -----------------------------------------------------------------


def test_every_kind_occurs_in_a_sensible_share(cases):
    n = len(cases)
    for kind in DUPLICATE_KINDS:
        share = sum(_has_duplicate(c, kind) for c in cases) / n
        assert 0.15 <= share <= 0.45, (kind, share)
    for kind in DECOY_KINDS:
        share = sum(_has_decoy(c, kind) for c in cases) / n
        assert 0.30 <= share <= 0.75, (kind, share)
    no_duplicate = sum(not c.labels["duplicates"] for c in cases) / n
    assert 0.15 <= no_duplicate <= 0.20, no_duplicate
    assert all(c.labels["decoys"] for c in cases)  # a ledger without a duplicate still has decoys
    labels = [d for c in cases for d in c.labels["duplicates"]]
    assert 0.1 <= sum(d["cross_entity"] for d in labels) / len(labels) <= 0.5
    same_number = [d for c in cases for d in c.labels["decoys"] if "same_amount" in d]
    assert 0.3 <= sum(d["same_amount"] for d in same_number) / len(same_number) <= 0.7
    assert Counter(c.difficulty for c in cases).keys() == {"easy", "medium", "hard"}


def test_difficulty_sets_the_size(cases):
    for case in cases:
        cfg = DIFFICULTIES[case.difficulty]
        low, high = cfg["payments"]
        assert low <= len(case.documents["payments"]) <= high, case.seed
        assert len(case.labels["duplicates"]) <= max(cfg["duplicates"][0])
        assert cfg["decoys"][0] <= len(case.labels["decoys"]) <= cfg["decoys"][1]
    easy = Counter(
        d["kind"] for c in cases if c.difficulty == "easy" for d in c.labels["duplicates"]
    )
    assert easy["EXACT_REPEAT"] + easy["REFORMATTED_NUMBER"] > 0.75 * sum(easy.values())
    assert not easy["OCR_MISREAD"]
    for case in cases:
        if case.difficulty == "hard" and case.labels["duplicates"]:
            assert _has_duplicate(case, "OCR_MISREAD") or _has_duplicate(
                case, "SECOND_VENDOR_RECORD"
            )


def test_ledgers_are_well_formed(cases):
    for case in cases[:500]:
        docs = case.documents
        payments = docs["payments"]
        vendors = {v["vendor_id"] for v in docs["vendors"]}
        assert payments == sorted(payments, key=lambda p: (p["payment_date"], p["payment_id"]))
        assert len({p["payment_id"] for p in payments}) == len(payments)
        assert 6 <= len(docs["vendors"]) <= 25
        for p in payments:
            assert re.fullmatch(r"PAY-\d{6}", p["payment_id"])
            assert p["vendor_id"] in vendors and p["entity"] in docs["entities"]
            assert docs["period_start"] <= p["payment_date"] <= docs["period_end"]
            assert p["invoice_date"] <= p["payment_date"]
            if p["document_type"] == "INVOICE":
                assert p["amount"] > 0 and p["reference"] is None
            else:
                assert p["document_type"] == "CREDIT_NOTE"
                assert p["amount"] < 0 and p["reference"]
    twice = sum(
        len({v["tax_id"] for v in c.documents["vendors"]}) < len(c.documents["vendors"])
        for c in cases
    )
    assert twice > 0.5 * len(cases)  # suppliers set up twice are common, not a tell


def test_payment_ids_say_nothing_about_which_payment_is_the_repeat(cases):
    labels = [d for c in cases for d in c.labels["duplicates"]]
    later_id = sum(d["payment_id"] > d["duplicate_of"] for d in labels) / len(labels)
    assert 0.4 <= later_id <= 0.6


def test_generation_is_deterministic():
    assert generate_case(42).documents == generate_case(42).documents
    assert generate_case(42).labels == generate_case(42).labels
    assert generate_case(42).documents != generate_case(43).documents


def test_generation_does_not_depend_on_hash_randomisation():
    """String hashing is salted per process; a generator that iterated a set of strings would
    produce a different ledger in another process from the same seed."""
    code = (
        "import json; from procurement_gym.tasks.duplicate_payments import generate_case; "
        "print(json.dumps([generate_case(s).documents for s in range(20)]))"
    )
    env = {**os.environ, "PYTHONHASHSEED": "12345", "PYTHONPATH": str(REPO)}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout
    assert json.loads(out) == [generate_case(s).documents for s in range(20)]


# ---- grader -----------------------------------------------------------------------------------


def test_reference_answer_scores_one(cases):
    picks = [
        next(c for c in cases if not c.labels["duplicates"]),
        next(c for c in cases if len(c.labels["duplicates"]) >= 3),
        next(c for c in cases if _has_decoy(c, "CREDIT_AND_REBILL") and c.labels["duplicates"]),
    ]
    for case in picks:
        truth = reference(case.documents)
        cell = json.dumps(truth)  # what the dataset stores as the answer
        assert grade(json.dumps(solve(case.documents)), cell).reward == 1.0
        assert grade(truth, truth).reward == 1.0  # extra keys in the answer are ignored


def test_reference_is_self_sufficient(cases):
    case = next(c for c in cases if len(c.labels["duplicates"]) >= 2)
    truth = json.loads(json.dumps(reference(case.documents)))
    ids = sorted(p["payment_id"] for p in case.documents["payments"])
    assert truth["payment_ids"] == ids and sorted(truth["amounts"]) == ids
    for d in truth["duplicates"]:
        assert truth["groups"][d["payment_id"]] == truth["groups"][d["duplicate_of"]]


def test_answer_inside_prose_and_reasoning_is_found(cases):
    case = next(c for c in cases if c.labels["duplicates"])
    truth = reference(case.documents)
    answer = json.dumps(solve(case.documents))
    text = f"<think>check {{the}} keys</think>Findings:\n```json\n{answer}\n```"
    assert grade(text, truth).reward == 1.0


def test_unparseable_answers_score_zero(cases):
    truth = reference(cases[0].documents)
    pid = truth["payment_ids"][0]
    for bad in [
        "no duplicates found",
        "{not json}",
        {"total_recoverable": 0},
        {"duplicates": pid},
        {"duplicates": [pid]},
        {"duplicates": [{"payment_id": 5, "duplicate_of": pid}]},
        {"duplicates": [{"duplicate_of": pid}]},
    ]:
        result = grade(bad, truth)
        assert result.reward == 0.0 and not result.parsed, bad


def test_a_payment_not_in_the_ledger_scores_zero(cases):
    case = next(c for c in cases if c.labels["duplicates"])
    truth = reference(case.documents)
    answer = solve(case.documents)
    real = answer["duplicates"][0]["payment_id"]
    fake = next(f"PAY-{n:06d}" for n in range(100_000) if f"PAY-{n:06d}" not in truth["amounts"])
    for extra in [
        {"payment_id": fake, "duplicate_of": real},
        {"payment_id": real, "duplicate_of": fake},
        {"payment_id": truth["payment_ids"][-1], "duplicate_of": None},
    ]:
        result = grade({**answer, "duplicates": [extra, *answer["duplicates"]]}, truth)
        assert result.reward == 0.0 and result.fabricated_payment, extra


def test_repeated_flags_count_once(cases):
    case = next(c for c in cases if len(c.labels["duplicates"]) >= 2)
    answer = solve(case.documents)
    doubled = {**answer, "duplicates": answer["duplicates"] * 2}
    assert grade(doubled, reference(case.documents)).reward == 1.0
    lower = [{**d, "payment_id": d["payment_id"].lower()} for d in answer["duplicates"]]
    assert grade({**answer, "duplicates": lower}, reference(case.documents)).reward == 1.0


def test_ledger_without_duplicates(cases):
    case = next(c for c in cases if not c.labels["duplicates"] and _has_decoy(c, "RECURRING_FEE"))
    truth = reference(case.documents)
    assert grade({"duplicates": [], "total_recoverable": 0}, truth).reward == 1.0
    assert grade({"duplicates": []}, truth).reward == pytest.approx(0.9)
    fees = next(d for d in case.labels["decoys"] if d["kind"] == "RECURRING_FEE")["payments"]
    flagged = {"duplicates": [{"payment_id": fees[-1], "duplicate_of": fees[0]}]}
    # A spurious flag on a clean ledger earns nothing: no F1, no link credit, and a total of 0 that
    # its own flag contradicts earns no total credit either.
    result = grade({**flagged, "total_recoverable": 0}, truth)
    assert result.weighted_f1 == 0.0 and result.reward == 0.0
    fee_total = truth["amounts"][fees[-1]]
    assert grade({**flagged, "total_recoverable": fee_total}, truth).reward == 0.0


def test_missing_a_duplicate_costs_its_share_of_the_amount(cases):
    case = next(c for c in cases if len(c.labels["duplicates"]) >= 2)
    truth = reference(case.documents)
    weight = {pid: abs(D(a)) for pid, a in truth["amounts"].items()}
    dropped, *kept = truth["duplicates"]
    total = sum(weight[d["payment_id"]] for d in truth["duplicates"])
    recall = float((total - weight[dropped["payment_id"]]) / total)
    answer = {"duplicates": kept, "total_recoverable": truth["total_recoverable"]}
    result = grade(answer, truth)
    assert result.precision == 1.0 and result.recall == pytest.approx(recall, abs=1e-6)
    # The reported total is the true one, but the answer's own list sums to less, so the total
    # earns nothing; the links of the duplicates it did find still count.
    assert not result.recoverable_correct
    assert result.reward == pytest.approx(0.8 * 2 * recall / (1 + recall) + 0.1, abs=1e-6)


def test_flagging_a_decoy_costs_precision_by_amount(cases):
    case = next(c for c in cases if c.labels["duplicates"] and _has_decoy(c, "INSTALMENTS"))
    truth = reference(case.documents)
    weight = {pid: abs(D(a)) for pid, a in truth["amounts"].items()}
    instalments = next(d for d in case.labels["decoys"] if d["kind"] == "INSTALMENTS")["payments"]
    answer = solve(case.documents)
    extra = {"payment_id": instalments[-1], "duplicate_of": instalments[0]}
    result = grade({**answer, "duplicates": [*answer["duplicates"], extra]}, truth)
    total = sum(weight[d["payment_id"]] for d in truth["duplicates"])
    assert result.recall == 1.0
    assert result.precision == pytest.approx(
        float(total / (total + weight[instalments[-1]])), abs=1e-6
    )


def test_links_must_point_into_the_same_invoice(cases):
    case = next(c for c in cases if len(c.labels["duplicates"]) >= 2)
    truth = reference(case.documents)
    answer = solve(case.documents)
    first, second = answer["duplicates"][:2]
    to_self = [{**first, "duplicate_of": first["payment_id"]}, *answer["duplicates"][1:]]
    elsewhere = [{**first, "duplicate_of": second["duplicate_of"]}, *answer["duplicates"][1:]]
    n = len(answer["duplicates"])
    for duplicates in (to_self, elsewhere):
        result = grade({**answer, "duplicates": duplicates}, truth)
        assert result.weighted_f1 == 1.0 and result.link_accuracy == pytest.approx((n - 1) / n)


def test_flagging_the_original_instead_of_the_repeat_earns_nothing_but_the_total(cases):
    case = next(c for c in cases if len(c.labels["duplicates"]) == 1)
    truth = reference(case.documents)
    (dup,) = truth["duplicates"]
    swapped = {"payment_id": dup["duplicate_of"], "duplicate_of": dup["payment_id"]}
    result = grade(
        {"duplicates": [swapped], "total_recoverable": truth["total_recoverable"]}, truth
    )
    assert result.weighted_f1 == 0.0 and result.reward == pytest.approx(0.1)


def test_total_recoverable_tolerance_is_one_cent(cases):
    case = next(c for c in cases if c.labels["duplicates"])
    truth = reference(case.documents)
    answer = solve(case.documents)
    total = D(answer["total_recoverable"])
    assert grade({**answer, "total_recoverable": str(total + D("0.01"))}, truth).recoverable_correct
    assert not grade(
        {**answer, "total_recoverable": float(total + D("0.02"))}, truth
    ).recoverable_correct


# ---- hostile completions ----------------------------------------------------------------------

HOSTILE_VALUES = [
    None,
    True,
    "abc",
    "NaN",
    "Infinity",
    "1E+9999999",
    "1e999",
    1e308,
    -1e308,
    float("inf"),
    float("nan"),
    [],
    {},
    [1, 2],
    {"a": 1},
    "",
    " ",
    "12.3.4",
    10**400,
]
DEEP = "{" + '"a":' + "[" * 50_000 + "]" * 50_000 + "}"


def test_grader_never_raises_on_hostile_completions(cases):
    case = next(c for c in cases if c.labels["duplicates"])
    truth = json.dumps(reference(case.documents))
    pid = case.labels["duplicates"][0]["payment_id"]
    other = case.labels["duplicates"][0]["duplicate_of"]
    candidates = []
    for value in HOSTILE_VALUES:
        candidates += [
            {"duplicates": value, "total_recoverable": 0},
            {"duplicates": [], "total_recoverable": value},
            {"duplicates": [value], "total_recoverable": 0},
            {"duplicates": [{"payment_id": value, "duplicate_of": other}]},
            {"duplicates": [{"payment_id": pid, "duplicate_of": value}], "total_recoverable": 1},
        ]
    for candidate in candidates:
        assert 0.0 <= grade(json.dumps(candidate, allow_nan=True), truth).reward <= 1.0
        assert 0.0 <= grade(candidate, truth).reward <= 1.0
    for text in [DEEP, "{" * 100_000, '{"duplicates": [' * 10_000, "x" * 1_000_000, None, 42]:
        assert grade(text, truth).reward == 0.0


# ---- prompts ----------------------------------------------------------------------------------


def test_prompt_carries_the_whole_ledger(cases):
    case = next(c for c in cases if c.difficulty == "medium")
    messages = single_turn_messages(case.documents)
    assert messages[0]["content"] == POLICY
    blocks = re.findall(r"```json\n(.*?)\n```", messages[1]["content"], re.DOTALL)
    vendors, payments = (json.loads(b) for b in blocks)
    assert vendors == case.documents["vendors"]
    shown = [{k: v for k, v in p.items() if v is not None} for p in case.documents["payments"]]
    assert payments == shown


def test_hard_prompts_stay_under_nine_thousand_tokens():
    sizes = [
        estimated_tokens(single_turn_messages(generate_case(seed, "hard").documents))
        for seed in TEST_SPLIT[:200]
    ]
    assert max(sizes) < 9000, max(sizes)


# ---- shortcuts --------------------------------------------------------------------------------

SHORTCUT_CEILINGS = {
    "flag_nothing": 0.25,
    "same_vendor_same_amount": 0.5,
    "exact_number_only": 0.45,
    "fuzzy_number_any_amount": 0.85,
    "ignore_credit_notes": 0.85,
}


def test_shortcuts_score_clearly_below_the_reference():
    table = evaluate(TEST_SPLIT)
    print(f"\n{'policy':26s} {'all':>6s} {'easy':>6s} {'medium':>6s} {'hard':>6s}")
    for name, row in table.items():
        print(
            f"{name:26s} " + " ".join(f"{row[k]:6.3f}" for k in ("all", "easy", "medium", "hard"))
        )
    assert all(v == 1.0 for v in table["reference_solver"].values())
    for name, ceiling in SHORTCUT_CEILINGS.items():
        assert table[name]["all"] < ceiling, (name, table[name])
