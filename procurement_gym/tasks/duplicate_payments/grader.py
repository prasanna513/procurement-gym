"""Deterministic reward for duplicate-payment detection.

reward = 0.8 * F1 over the flagged duplicate payments, weighted by |amount|
       + 0.1 * link accuracy (each correctly flagged duplicate points at a payment of its invoice)
       + 0.1 * total_recoverable within 0.01 of the true total and of the answer's own flags

Weighting by amount means missing a large duplicate costs more than missing a small one, which is
what a recovery audit is paid on. Edge cases of the F1: with no true duplicates, flagging nothing
scores 1 and flagging anything scores 0; with true duplicates, flagging nothing scores 0.

Two rules override the sum:
- an answer without a `duplicates` list of objects, each with a string payment_id, scores 0;
- an answer that names a payment_id or duplicate_of that is not in the ledger scores 0. A
  recovery claim against a payment that does not exist is fabricated evidence.

The grader works from `solver.reference` output alone and never raises, whatever the completion.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal

from procurement_gym.money import CENT, D, parse_amount
from procurement_gym.parsing import extract_json_object

WEIGHTS = {"f1": 0.8, "links": 0.1, "recoverable": 0.1}
ZERO = Decimal("0")


@dataclass(frozen=True)
class Grade:
    reward: float
    parsed: bool
    fabricated_payment: bool = False
    precision: float = 0.0
    recall: float = 0.0
    weighted_f1: float = 0.0
    link_accuracy: float = 0.0
    recoverable_correct: bool = False
    feedback: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _payment_id(value: object) -> str | None:
    return value.strip().upper() if isinstance(value, str) else None


def _flags(raw: object) -> dict[str, object] | None:
    """payment_id -> duplicate_of as given (first occurrence wins), or None if malformed."""
    if not isinstance(raw, list):
        return None
    flags: dict[str, object] = {}
    for item in raw:
        if not isinstance(item, dict):
            return None
        payment_id = _payment_id(item.get("payment_id"))
        if payment_id is None:
            return None
        flags.setdefault(payment_id, item.get("duplicate_of"))
    return flags


def _short(ids: set[str]) -> str:
    listed = sorted(ids)
    return (", ".join(listed[:5]) + (" ..." if len(listed) > 5 else "")) or "none"


def grade(completion: object, reference: dict | str) -> Grade:
    """Score a completion (text or an already-parsed dict) against `solver.reference` output."""
    if isinstance(reference, str):
        reference = json.loads(reference)
    answer = extract_json_object(completion)
    if answer is None:
        return Grade(reward=0.0, parsed=False, feedback="no JSON object found")
    raw_flags = _flags(answer.get("duplicates"))
    if raw_flags is None:
        return Grade(
            reward=0.0,
            parsed=False,
            feedback="answer must carry a duplicates list of objects with a string payment_id",
        )

    ledger = set(reference["payment_ids"])
    flags: dict[str, str] = {}
    for payment_id, original in raw_flags.items():
        original_id = _payment_id(original)
        if payment_id not in ledger or original_id not in ledger:
            missing = payment_id if payment_id not in ledger else original
            shown = missing[:40] if isinstance(missing, str) else type(missing).__name__
            return Grade(
                reward=0.0,
                parsed=True,
                fabricated_payment=True,
                feedback=f"{shown!r} is not a payment in the ledger",
            )
        flags[payment_id] = original_id

    truth = {d["payment_id"]: d["duplicate_of"] for d in reference["duplicates"]}
    amounts = reference["amounts"]
    predicted, expected = set(flags), set(truth)
    hits = predicted & expected

    def total(ids: set[str]) -> Decimal:
        return sum((abs(D(amounts[pid])) for pid in ids), ZERO)

    if not expected:
        precision = recall = f1 = 0.0 if predicted else 1.0
    elif not predicted:
        precision, recall, f1 = 0.0, 0.0, 0.0
    else:
        flagged = total(predicted)
        precision = float(total(hits) / flagged) if flagged else 0.0
        recall = float(total(hits) / total(expected))
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    groups = reference["groups"]
    if hits:
        linked = sum(
            1 for pid in hits if flags[pid] != pid and groups.get(flags[pid]) == groups[pid]
        )
        links = linked / len(hits)
    else:
        # With nothing found there are no links to judge. Only the clean answer to a clean ledger
        # earns them: a ledger with no duplicates where something was flagged anyway gets no link
        # credit, or a spurious flag would still collect a tenth of the reward.
        links = 1.0 if not expected and not predicted else 0.0

    # The total must be right AND be the sum of the answer's own flags. Without the second check,
    # an answer could flag a payment and still report the true total (0 on a clean ledger), and
    # collect this tenth of the reward for a number its own list contradicts.
    reported = parse_amount(answer.get("total_recoverable"))
    recoverable_ok = (
        reported is not None
        and abs(reported - D(reference["total_recoverable"])) <= CENT
        and abs(reported - sum((D(amounts[pid]) for pid in predicted), ZERO)) <= CENT
    )

    reward = WEIGHTS["f1"] * f1 + WEIGHTS["links"] * links + WEIGHTS["recoverable"] * recoverable_ok
    feedback = (
        f"missed {_short(expected - predicted)}; spurious {_short(predicted - expected)}; "
        f"links {links:.2f}; total_recoverable {'ok' if recoverable_ok else 'wrong'}"
    )
    return Grade(
        reward=round(reward, 6),
        parsed=True,
        precision=round(precision, 6),
        recall=round(recall, 6),
        weighted_f1=round(f1, 6),
        link_accuracy=round(links, 6),
        recoverable_correct=recoverable_ok,
        feedback=feedback,
    )
