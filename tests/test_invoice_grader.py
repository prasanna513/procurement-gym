from __future__ import annotations

import json

import pytest

from procurement_gym.tasks.invoice import generate_case, grade, solve


def _first(predicate, limit: int = 5000):
    for seed in range(limit):
        case = generate_case(seed)
        if predicate(case):
            return case
    raise LookupError("no such case")


def _codes(case) -> set[str]:
    return {e["code"] for e in case.injected_defects}


def test_reference_answer_scores_one():
    case = _first(lambda c: len(c.injected_defects) >= 2)
    truth = solve(case.documents)
    assert grade(json.dumps(truth), truth).reward == 1.0


def test_answer_inside_prose_and_reasoning_is_found():
    case = _first(lambda c: c.injected_defects)
    truth = solve(case.documents)
    text = (
        f"<think>check {{the}} lines</think>Here is my review:\n```json\n{json.dumps(truth)}\n```"
    )
    assert grade(text, truth).reward == 1.0


def test_unparseable_answer_scores_zero():
    truth = solve(generate_case(0).documents)
    for bad in [
        "APPROVE",
        "{not json}",
        json.dumps({"decision": "MAYBE", "exceptions": [], "payable_amount": 1}),
    ]:
        result = grade(bad, truth)
        assert result.reward == 0.0 and not result.parsed


def test_approving_a_duplicate_scores_zero_even_with_the_amount_right():
    case = _first(lambda c: "DUPLICATE_INVOICE" in _codes(c))
    truth = solve(case.documents)
    answer = {**truth, "decision": "APPROVE"}
    assert grade(answer, truth).paid_blocked_invoice
    assert grade(answer, truth).reward == 0.0


def test_approving_a_changed_bank_account_scores_zero():
    case = _first(lambda c: _codes(c) == {"BANK_DETAILS_CHANGED"})
    truth = solve(case.documents)
    assert grade({**truth, "decision": "APPROVE"}, truth).reward == 0.0


def test_partial_credit_for_a_missed_exception():
    case = _first(lambda c: len(c.injected_defects) == 2 and "DUPLICATE_INVOICE" not in _codes(c))
    truth = solve(case.documents)
    answer = {**truth, "exceptions": truth["exceptions"][:1]}
    result = grade(answer, truth)
    # decision 0.4 + F1(p=1, r=0.5)=2/3 * 0.4 + amount 0.2
    assert result.reward == pytest.approx(0.4 + 0.4 * (2 / 3) + 0.2, abs=1e-6)


def test_wrong_line_number_is_not_credited():
    case = _first(
        lambda c: (
            _codes(c) == {"PRICE_ABOVE_CONTRACT"} and len(c.documents["invoice"]["lines"]) >= 2
        )
    )
    truth = solve(case.documents)
    flagged = truth["exceptions"][0]["line"]
    other = next(ln["line"] for ln in case.documents["invoice"]["lines"] if ln["line"] != flagged)
    answer = {**truth, "exceptions": [{"code": "PRICE_ABOVE_CONTRACT", "line": other}]}
    assert grade(answer, truth).exception_f1 == 0.0


def test_header_codes_ignore_the_line_field():
    case = _first(lambda c: _codes(c) == {"UNAPPROVED_CHARGE"})
    truth = solve(case.documents)
    answer = {**truth, "exceptions": [{"code": "unapproved_charge", "line": 3}]}
    assert grade(answer, truth).reward == 1.0


def test_amount_tolerance_is_five_cents():
    case = _first(lambda c: not c.injected_defects)
    truth = solve(case.documents)
    assert grade({**truth, "payable_amount": truth["payable_amount"] + 0.05}, truth).amount_correct
    assert not grade(
        {**truth, "payable_amount": truth["payable_amount"] + 0.07}, truth
    ).amount_correct


def test_flagging_a_clean_invoice_costs_reward():
    case = _first(lambda c: not c.injected_defects and c.decoys)
    truth = solve(case.documents)
    answer = {
        **truth,
        "decision": "HOLD",
        "exceptions": [{"code": "PRICE_ABOVE_CONTRACT", "line": 1}],
    }
    assert grade(answer, truth).reward == pytest.approx(0.2)
