"""Synthetic payment runs: open invoices, their terms, today's date and the cash available.

The run is built so the cash limit binds, which makes the problem a small 0/1 knapsack: sorting by
discount rate is a strong heuristic but not an optimal one. Decoys are invoices that look payable
and are not: on hold, past the discount window by one day, or on terms with no discount.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from procurement_gym import catalog
from procurement_gym.money import D, as_number, money
from procurement_gym.tasks.early_payment.solver import eligible_invoices

DIFFICULTIES = {
    "easy": {"invoices": (4, 6), "hold_prob": 0.0, "boundary_prob": 0.0},
    "medium": {"invoices": (7, 10), "hold_prob": 0.12, "boundary_prob": 0.25},
    "hard": {"invoices": (11, 14), "hold_prob": 0.15, "boundary_prob": 0.4},
}
DIFFICULTY_WEIGHTS = {"easy": 30, "medium": 40, "hard": 30}
MAX_ELIGIBLE = 10  # keeps the exact solver's subset search at 2**10
# Annual cost of capital. Against these, 2/10 Net 30 (about 37% annualised) is always worth
# taking while 0.5/10 Net 30 (about 9%) often is not.
COST_OF_CAPITAL_PCT = ("6", "8", "10", "12", "15", "18", "20", "24")

DISCOUNT_TERMS = [t for t in catalog.PAYMENT_TERMS if D(t["discount_pct"]) > 0]
NET_TERMS = [t for t in catalog.PAYMENT_TERMS if D(t["discount_pct"]) == 0]


@dataclass
class GeneratedRun:
    case_id: str
    seed: int
    difficulty: str
    documents: dict


def generate_case(seed: int, difficulty: str | None = None) -> GeneratedRun:
    rng = random.Random(f"early-payment/{seed}")
    if difficulty is None:
        names = list(DIFFICULTY_WEIGHTS)
        difficulty = rng.choices(names, weights=[DIFFICULTY_WEIGHTS[n] for n in names])[0]
    cfg = DIFFICULTIES[difficulty]
    regime = rng.choice(catalog.REGIMES)
    scale = D(regime["price_scale"])
    today = date(2025, 2, 3) + timedelta(days=rng.randint(0, 600))

    cost_of_capital = float(rng.choice(COST_OF_CAPITAL_PCT))
    while True:  # a run with fewer than two worthwhile invoices teaches nothing
        invoices, _ = _draw_invoices(rng, cfg, regime, scale, today)
        documents = {
            "today": today.isoformat(),
            "currency": regime["currency"],
            "cost_of_capital_pct": cost_of_capital,
            "cash_available": 0.0,
            "invoices": invoices,
        }
        worthwhile = [e for e in eligible_invoices(documents) if e["net_benefit"] > 0]
        if len(worthwhile) >= 2:
            break
    # Budget: a fraction of what paying every worthwhile invoice early would cost, so it binds.
    full_cost = sum((e["cost"] for e in worthwhile), Decimal("0"))
    unit = money(100 * scale)
    budget = (full_cost * D(rng.uniform(0.35, 0.8)) // unit) * unit
    documents["cash_available"] = as_number(budget)
    return GeneratedRun(
        case_id=f"pay-{seed:07d}", seed=seed, difficulty=difficulty, documents=documents
    )


def _draw_invoices(
    rng: random.Random, cfg: dict, regime: dict, scale: Decimal, today: date
) -> tuple[list[dict], int]:
    invoices: list[dict] = []
    eligible = 0
    used: set[int] = set()
    for _ in range(rng.randint(*cfg["invoices"])):
        terms = rng.choice(NET_TERMS) if rng.random() < 0.15 else rng.choice(DISCOUNT_TERMS)
        window = terms["discount_days"]
        on_hold = rng.random() < cfg["hold_prob"]
        if window and rng.random() < cfg["boundary_prob"]:
            age = rng.choice([window, window + 1])  # the last eligible day, or one day late
        elif window and rng.random() < 0.7:
            age = rng.randint(0, window)
        else:
            age = rng.randint(window + 1, window + 25)
        payable_now = bool(window) and age <= window and not on_hold
        if payable_now and eligible >= MAX_ELIGIBLE:
            age = window + rng.randint(1, 10)
            payable_now = False
        eligible += payable_now
        number = rng.randint(10000, 999999)
        while number in used:
            number = rng.randint(10000, 999999)
        used.add(number)
        invoices.append(
            {
                "invoice_number": f"INV-{number}",
                "supplier_name": f"{rng.choice(catalog.SUPPLIER_PREFIXES)} "
                f"{rng.choice(catalog.SUPPLIER_CORES)} {regime['legal_suffix']}",
                "invoice_date": (today - timedelta(days=age)).isoformat(),
                "amount": as_number(money(D(round(rng.lognormvariate(8.6, 0.9), 2)) * scale)),
                "payment_terms": terms["label"],
                "status": "ON_HOLD" if on_hold else "APPROVED",
            }
        )
    return invoices, eligible
