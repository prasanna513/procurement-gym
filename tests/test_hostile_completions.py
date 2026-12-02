"""A reward function runs inside the training loop: hostile model output must score 0, not raise.

Every input here once could, or plausibly could, crash a grader: overflowing amounts, infinite
line numbers, pathological nesting, wrong types in every field.
"""

from __future__ import annotations

import json

import pytest

from procurement_gym import dataset
from procurement_gym.rewards import score

HOSTILE_VALUES = [
    None,
    True,
    "abc",
    "NaN",
    "Infinity",
    "-Infinity",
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

DEEP = "{" + '"a":' * 1 + "[" * 50_000 + "]" * 50_000 + "}"


def _invoice_answers():
    for value in HOSTILE_VALUES:
        yield {"decision": "HOLD", "exceptions": [], "payable_amount": value}
        yield {"decision": value, "exceptions": [], "payable_amount": 1}
        yield {"decision": "HOLD", "exceptions": value, "payable_amount": 1}
        yield {
            "decision": "HOLD",
            "exceptions": [{"code": "QTY_EXCEEDS_RECEIPT", "line": value}],
            "payable_amount": 1,
        }
        yield {"decision": "HOLD", "exceptions": [{"code": value, "line": 1}], "payable_amount": 1}


def _payment_answers():
    for value in HOSTILE_VALUES:
        yield {"pay_now": value, "net_benefit": 0}
        yield {"pay_now": [], "net_benefit": value}
        yield {"pay_now": [value], "net_benefit": 0}


@pytest.mark.parametrize("task", ["invoice_exceptions", "invoice_agent"])
def test_invoice_grader_never_raises(task):
    answer = dataset.row(task, 3)["answer"]
    for candidate in _invoice_answers():
        text = (
            json.dumps(candidate, allow_nan=True) if not isinstance(candidate, str) else candidate
        )
        assert 0.0 <= score(task, text, answer) <= 1.0
        assert 0.0 <= score(task, candidate, answer) <= 1.0
    for text in [DEEP, "{" * 100_000, '{"decision": "HOLD"' * 10_000, "x" * 1_000_000]:
        assert score(task, text, answer) == 0.0


def _duplicate_answers():
    for value in HOSTILE_VALUES:
        yield {"duplicates": value, "total_recoverable": 0}
        yield {"duplicates": [], "total_recoverable": value}
        yield {"duplicates": [value], "total_recoverable": 0}
        yield {"duplicates": [{"payment_id": value, "duplicate_of": value}]}


def test_duplicate_payments_grader_never_raises():
    answer = dataset.row("duplicate_payments", 3)["answer"]
    for candidate in _duplicate_answers():
        text = json.dumps(candidate, allow_nan=True)
        assert 0.0 <= score("duplicate_payments", text, answer) <= 1.0
        assert 0.0 <= score("duplicate_payments", candidate, answer) <= 1.0
    for text in [DEEP, "{" * 100_000, '{"duplicates": [' * 10_000, "x" * 1_000_000]:
        assert score("duplicate_payments", text, answer) == 0.0


def test_early_payment_grader_never_raises():
    answer = dataset.row("early_payment", 3)["answer"]
    for candidate in _payment_answers():
        text = json.dumps(candidate, allow_nan=True)
        assert 0.0 <= score("early_payment", text, answer) <= 1.0
        assert 0.0 <= score("early_payment", candidate, answer) <= 1.0
    assert score("early_payment", DEEP, answer) == 0.0
