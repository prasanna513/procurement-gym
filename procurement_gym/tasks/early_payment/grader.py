"""Economic reward for the early-payment run.

reward = 0.9 * (net benefit captured / best possible net benefit) + 0.1 * (reported benefit right)

A plan that breaks a hard rule scores 0: paying an invoice that is on hold, outside its discount
window, on no-discount terms or not in the run; listing an invoice twice; or spending more than the
cash available. Those are the mistakes a treasury team cannot take back. A plan whose net benefit
is negative (it destroys value) also scores 0.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation

from procurement_gym.money import CENT, D
from procurement_gym.parsing import extract_json_object
from procurement_gym.tasks.early_payment.solver import eligible_invoices, solve


@dataclass(frozen=True)
class Grade:
    reward: float
    parsed: bool
    feasible: bool = False
    value_ratio: float = 0.0
    reported_benefit_correct: bool = False
    feedback: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def grade(completion: object, documents: dict | str) -> Grade:
    """Score a plan against the run's documents (the optimum is recomputed, never trusted)."""
    if isinstance(documents, str):
        documents = json.loads(documents)
    answer = extract_json_object(completion)
    if answer is None or not isinstance(answer.get("pay_now"), list):
        return Grade(reward=0.0, parsed=False, feedback="answer must carry a pay_now list")
    if not all(isinstance(n, str) for n in answer["pay_now"]):
        return Grade(reward=0.0, parsed=False, feedback="pay_now must list invoice numbers")

    payable = {e["invoice_number"]: e for e in eligible_invoices(documents)}
    chosen = [n.strip() for n in answer["pay_now"]]
    if len(set(chosen)) != len(chosen):
        return Grade(reward=0.0, parsed=True, feedback="an invoice is listed twice")
    not_payable = [n for n in chosen if n not in payable]
    if not_payable:
        return Grade(reward=0.0, parsed=True, feedback=f"not payable early today: {not_payable}")
    cost = sum((payable[n]["cost"] for n in chosen), Decimal("0"))
    if cost > D(documents["cash_available"]):
        return Grade(reward=0.0, parsed=True, feedback=f"spends {cost}, over the cash available")

    value = sum((payable[n]["net_benefit"] for n in chosen), Decimal("0"))
    best = D(solve(documents)["net_benefit"])
    if best > 0:
        ratio = max(0.0, float(value / best))
    else:
        ratio = 1.0 if not chosen else 0.0
    try:
        reported_ok = abs(D(answer.get("net_benefit")) - value) <= CENT
    except (InvalidOperation, TypeError, ValueError):
        reported_ok = False
    reward = 0.0 if value < 0 else 0.9 * ratio + 0.1 * reported_ok
    return Grade(
        reward=round(reward, 6),
        parsed=True,
        feasible=True,
        value_ratio=round(ratio, 6),
        reported_benefit_correct=reported_ok,
        feedback=f"net benefit {value} of {best} available",
    )
