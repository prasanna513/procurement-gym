from __future__ import annotations

import json
from itertools import combinations

import pytest

from procurement_gym.money import D
from procurement_gym.tasks.early_payment import eligible_invoices, generate_case, grade, solve
from procurement_gym.tasks.early_payment.solver import parse_terms


@pytest.mark.parametrize(
    "label,expected",
    [
        ("2/10 Net 30", (D("2"), 10, 30)),
        ("1.5/15 Net 45", (D("1.5"), 15, 45)),
        ("Net 60", (D("0"), 0, 60)),
    ],
)
def test_parse_terms(label, expected):
    assert parse_terms(label) == expected


def test_runs_have_a_binding_budget_and_worthwhile_invoices():
    for seed in range(300):
        docs = generate_case(seed).documents
        worthwhile = [e for e in eligible_invoices(docs) if e["net_benefit"] > 0]
        assert len(worthwhile) >= 2
        assert D(docs["cash_available"]) < sum(e["cost"] for e in worthwhile)


def test_optimum_beats_or_ties_every_feasible_subset():
    for seed in range(60):
        docs = generate_case(seed).documents
        best = D(solve(docs)["net_benefit"])
        cands = eligible_invoices(docs)
        budget = D(docs["cash_available"])
        for k in range(len(cands) + 1):
            for subset in combinations(cands, k):
                if sum((c["cost"] for c in subset), D(0)) <= budget:
                    assert sum((c["net_benefit"] for c in subset), D(0)) <= best


def test_optimal_plan_scores_one():
    docs = generate_case(3).documents
    assert grade(json.dumps(solve(docs)), docs).reward == 1.0


def test_paying_an_invoice_on_hold_scores_zero():
    for seed in range(2000):
        docs = generate_case(seed).documents
        held = [i for i in docs["invoices"] if i["status"] == "ON_HOLD"]
        if held:
            plan = solve(docs)
            plan["pay_now"].append(held[0]["invoice_number"])
            result = grade(plan, docs)
            assert result.reward == 0.0 and "not payable" in result.feedback
            return
    pytest.fail("no run with an invoice on hold")


def test_overspending_scores_zero():
    docs = generate_case(5).documents
    everything = [e["invoice_number"] for e in eligible_invoices(docs)]
    assert grade({"pay_now": everything, "net_benefit": 0}, docs).reward == 0.0


def test_value_destroying_invoice_lowers_the_reward():
    for seed in range(2000):
        docs = generate_case(seed).documents
        losers = [e for e in eligible_invoices(docs) if e["net_benefit"] < 0]
        plan = solve(docs)
        spare = D(docs["cash_available"]) - D(plan["total_cash_out"])
        fits = [e for e in losers if e["cost"] <= spare]
        if fits:
            worse = {"pay_now": plan["pay_now"] + [fits[0]["invoice_number"]], "net_benefit": 0}
            assert grade(worse, docs).reward < grade(plan, docs).reward
            return
    pytest.fail("no run with an affordable value-destroying invoice")
