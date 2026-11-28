"""Exact solver for the early-payment run, and the eligibility and value rules the grader shares.

Paying early is worth it only when the discount beats what the cash would have earned until the
net due date. Each eligible invoice therefore carries a net benefit:

    saving      = amount x discount%
    cost        = amount - saving                      (cash out today)
    days_early  = net due date - today
    carry_cost  = cost x cost_of_capital% x days_early / 365
    net_benefit = saving - carry_cost

The optimum is the subset with the largest total net benefit whose cost fits the cash available.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from itertools import combinations

from procurement_gym.money import D, as_number, money

_TERMS = re.compile(r"^\s*(?:(\d+(?:\.\d+)?)/(\d+)\s+)?net\s+(\d+)\s*$", re.IGNORECASE)
ZERO = Decimal("0")


def parse_terms(label: str) -> tuple[Decimal, int, int]:
    """'2/10 Net 30' -> (2, 10, 30); 'Net 45' -> (0, 0, 45)."""
    match = _TERMS.match(label)
    if not match:
        raise ValueError(f"unrecognised payment terms {label!r}")
    pct, days, net = match.groups()
    return (D(pct) if pct else ZERO), (int(days) if days else 0), int(net)


def eligible_invoices(documents: dict) -> list[dict]:
    """Invoices that may be paid early today, with the cost, saving and net benefit of each."""
    today = date.fromisoformat(documents["today"])
    rate = D(documents["cost_of_capital_pct"]) / 100
    out = []
    for inv in documents["invoices"]:
        pct, window, net_days = parse_terms(inv["payment_terms"])
        age = (today - date.fromisoformat(inv["invoice_date"])).days
        if inv["status"] != "APPROVED" or pct == 0 or not 0 <= age <= window:
            continue
        amount = money(D(inv["amount"]))
        saving = money(amount * pct / 100)
        cost = amount - saving
        days_early = net_days - age
        carry = money(cost * rate * days_early / 365)
        out.append(
            {
                "invoice_number": inv["invoice_number"],
                "saving": saving,
                "cost": cost,
                "days_early": days_early,
                "carry_cost": carry,
                "net_benefit": saving - carry,
            }
        )
    return out


def solve(documents: dict) -> dict:
    """The net-benefit-maximising set within the cash limit. Ties go to the smaller outlay."""
    candidates = eligible_invoices(documents)
    budget = D(documents["cash_available"])
    best: tuple = (ZERO, ZERO, ())
    for size in range(1, len(candidates) + 1):
        for subset in combinations(candidates, size):
            cost = sum((c["cost"] for c in subset), ZERO)
            if cost > budget:
                continue
            value = sum((c["net_benefit"] for c in subset), ZERO)
            if (value, -cost) > (best[0], -best[1]):
                names = tuple(sorted(c["invoice_number"] for c in subset))
                best = (value, cost, names)
    value, cost, names = best
    return {
        "pay_now": list(names),
        "total_cash_out": as_number(cost),
        "net_benefit": as_number(value),
    }
