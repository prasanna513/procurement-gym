"""One entry point for every task's reward, keyed by the dataset's `task` column.

Trainers call `score(task, completion, answer)` with the row's `answer` cell; the cell carries
everything the grader needs, so a reward call never touches the generators.
"""

from __future__ import annotations

import json

from procurement_gym.tasks import duplicate_payments, early_payment, expense_audit, invoice

TASKS = (
    "invoice_exceptions",
    "invoice_agent",
    "early_payment",
    "duplicate_payments",
    "expense_audit",
    "expense_statement",
    "expense_statement_agent",
)


def score_detailed(task: str, completion: object, answer: str | dict) -> dict:
    reference = json.loads(answer) if isinstance(answer, str) else answer
    if task in ("invoice_exceptions", "invoice_agent"):
        return invoice.grade(completion, reference).as_dict()
    if task == "early_payment":
        return early_payment.grade(completion, reference["documents"]).as_dict()
    if task == "duplicate_payments":
        return duplicate_payments.grade(completion, reference).as_dict()
    if task == "expense_audit":
        return expense_audit.grade(completion, reference)
    if task in ("expense_statement", "expense_statement_agent"):
        return expense_audit.grade_statement(completion, reference)
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


def score(task: str, completion: object, answer: str | dict) -> float:
    return score_detailed(task, completion, answer)["reward"]
