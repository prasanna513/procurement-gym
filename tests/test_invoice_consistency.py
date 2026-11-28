"""The generator's injected labels and the solver's independent derivation must agree.

This is the property that makes the reward trustworthy: the defects planted in the documents, the
written policy (executed by the solver) and the score the grader hands out all say the same thing.
"""

from __future__ import annotations

from collections import Counter

import pytest

from procurement_gym.money import D
from procurement_gym.tasks.invoice import generate_case, solve
from procurement_gym.tasks.invoice.codes import ALL_CODES
from procurement_gym.tasks.invoice.generator import DECOYS

SEEDS = range(3000)


@pytest.fixture(scope="module")
def cases():
    return [generate_case(seed) for seed in SEEDS]


def test_solver_reproduces_every_injected_label(cases):
    mismatches = []
    for case in cases:
        truth = solve(case.documents)
        if truth["exceptions"] != case.injected_defects:
            mismatches.append((case.seed, case.injected_defects, truth["exceptions"]))
    assert not mismatches, f"{len(mismatches)} disagreements, first: {mismatches[:3]}"


def test_clean_invoices_are_payable_in_full(cases):
    clean = [c for c in cases if not c.injected_defects]
    assert len(clean) > 300  # roughly a quarter of cases carry no defect
    for case in clean:
        truth = solve(case.documents)
        assert truth["decision"] == "APPROVE"
        assert D(truth["payable_amount"]) == D(case.documents["invoice"]["total"]), case.seed


def test_generation_is_deterministic():
    assert generate_case(42).documents == generate_case(42).documents
    assert generate_case(42).documents != generate_case(43).documents


def test_every_code_and_decoy_is_exercised(cases):
    codes = Counter(e["code"] for c in cases for e in c.injected_defects)
    decoys = Counter(d for c in cases for d in c.decoys)
    assert set(codes) == set(ALL_CODES), codes
    assert set(decoys) == set(DECOYS), decoys


def test_decisions_follow_the_policy(cases):
    for case in cases[:500]:
        truth = solve(case.documents)
        codes = {e["code"] for e in truth["exceptions"]}
        if "DUPLICATE_INVOICE" in codes:
            assert truth["decision"] == "REJECT" and truth["payable_amount"] == 0
        elif codes:
            assert truth["decision"] == "HOLD"
        else:
            assert truth["decision"] == "APPROVE"


def test_payable_never_exceeds_invoice_total_when_only_overbilling(cases):
    """Line corrections and charge caps only ever reduce what is owed."""
    overbilling = {"PRICE_ABOVE_CONTRACT", "QTY_EXCEEDS_RECEIPT", "UNAPPROVED_CHARGE"}
    for case in cases:
        codes = {e["code"] for e in case.injected_defects}
        if codes and codes <= overbilling:
            truth = solve(case.documents)
            assert D(truth["payable_amount"]) < D(case.documents["invoice"]["total"]), case.seed
