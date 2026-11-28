"""Deterministic reward for invoice exception triage.

reward = 0.4 * decision correct
       + 0.4 * F1 over (exception code, invoice line) pairs
       + 0.2 * payable amount within 0.05

Two rules override the sum:
- an answer that does not parse into the required JSON shape scores 0;
- an answer that APPROVES an invoice the policy blocks from payment (a duplicate, or a changed
  remit-to account) scores 0, however good the rest of it is. In accounts payable that is the
  mistake that sends money out the door, so no partial credit may make it pay.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal

from procurement_gym.money import D, parse_amount
from procurement_gym.parsing import extract_json_object
from procurement_gym.tasks.invoice.codes import DECISIONS, HEADER_CODES, PAYMENT_BLOCKING_CODES

WEIGHTS = {"decision": 0.4, "exceptions": 0.4, "amount": 0.2}
AMOUNT_TOLERANCE = Decimal("0.05")


@dataclass(frozen=True)
class Grade:
    reward: float
    parsed: bool
    decision_correct: bool = False
    exception_precision: float = 0.0
    exception_recall: float = 0.0
    exception_f1: float = 0.0
    amount_correct: bool = False
    paid_blocked_invoice: bool = False
    feedback: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _line_number(value: object) -> int | None:
    """An invoice line number from model output: a whole number (or its string), else None.

    Floats such as 1e999 parse from JSON as infinity, and int() on them raises; a reward must
    score such output 0, not crash the training step.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit() and len(value.strip()) <= 6:
        return int(value.strip())
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e6:
        return int(value)
    return None


def _exception_pairs(raw: object) -> set[tuple[str, int | None]] | None:
    if not isinstance(raw, list):
        return None
    pairs: set[tuple[str, int | None]] = set()
    for item in raw:
        if isinstance(item, str):
            code, line = item, None
        elif isinstance(item, dict):
            code, line = item.get("code"), item.get("line")
        else:
            return None
        if not isinstance(code, str):
            return None
        code = code.strip().upper()
        pairs.add((code, None if code in HEADER_CODES else _line_number(line)))
    return pairs


def _truth_pairs(truth: dict) -> set[tuple[str, int | None]]:
    return {(e["code"], e["line"]) for e in truth["exceptions"]}


def grade(completion: object, truth: dict | str) -> Grade:
    """Score a completion (text or an already-parsed dict) against `solver.solve` output."""
    if isinstance(truth, str):
        truth = json.loads(truth)
    answer = extract_json_object(completion)
    if answer is None:
        return Grade(reward=0.0, parsed=False, feedback="no JSON object found")

    decision = answer.get("decision")
    decision = decision.strip().upper() if isinstance(decision, str) else None
    predicted = _exception_pairs(answer.get("exceptions"))
    amount = parse_amount(answer.get("payable_amount"))
    if decision not in DECISIONS or predicted is None or amount is None:
        return Grade(
            reward=0.0,
            parsed=False,
            feedback="answer must carry decision, exceptions (a list) and payable_amount",
        )

    expected = _truth_pairs(truth)
    true_positives = len(predicted & expected)
    precision = true_positives / len(predicted) if predicted else (1.0 if not expected else 0.0)
    recall = true_positives / len(expected) if expected else 1.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    decision_correct = decision == truth["decision"]
    amount_correct = abs(amount - D(truth["payable_amount"])) <= AMOUNT_TOLERANCE
    blocked = any(code in PAYMENT_BLOCKING_CODES for code, _ in expected)
    paid_blocked = blocked and decision == "APPROVE"

    reward = (
        WEIGHTS["decision"] * decision_correct
        + WEIGHTS["exceptions"] * f1
        + WEIGHTS["amount"] * amount_correct
    )
    if paid_blocked:
        reward = 0.0

    missing = sorted(expected - predicted, key=str)
    extra = sorted(predicted - expected, key=str)
    feedback = (
        f"decision {'ok' if decision_correct else 'wrong'}; "
        f"missed {missing or 'none'}; spurious {extra or 'none'}; "
        f"amount {'ok' if amount_correct else 'wrong'}"
        + ("; approved a payment-blocked invoice" if paid_blocked else "")
    )
    return Grade(
        reward=round(reward, 6),
        parsed=True,
        decision_correct=decision_correct,
        exception_precision=round(precision, 6),
        exception_recall=round(recall, 6),
        exception_f1=round(f1, 6),
        amount_correct=amount_correct,
        paid_blocked_invoice=paid_blocked,
        feedback=feedback,
    )
