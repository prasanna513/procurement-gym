"""Duplicate payment detection: find the payments in a paid-invoice ledger that paid the same
supplier invoice twice, past recurring fees, instalments, credit-and-rebill pairs and look-alike
suppliers. Graded by amount-weighted F1 against the exact policy answer."""

from procurement_gym.tasks.duplicate_payments.generator import (
    DECOY_KINDS,
    DUPLICATE_KINDS,
    GeneratedLedger,
    generate_case,
)
from procurement_gym.tasks.duplicate_payments.grader import Grade, grade
from procurement_gym.tasks.duplicate_payments.solver import (
    Rules,
    invoice_key,
    keys_match,
    reference,
    same_invoice,
    solve,
)

__all__ = [
    "DECOY_KINDS",
    "DUPLICATE_KINDS",
    "GeneratedLedger",
    "Grade",
    "Rules",
    "generate_case",
    "grade",
    "invoice_key",
    "keys_match",
    "reference",
    "same_invoice",
    "solve",
]
