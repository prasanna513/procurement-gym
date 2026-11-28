"""Exception codes and the normalisation rules the policy states."""

from __future__ import annotations

import re

LINE_CODES = (
    "UOM_MISMATCH",
    "LINE_TOTAL_MISMATCH",
    "QTY_EXCEEDS_RECEIPT",
    "PRICE_ABOVE_CONTRACT",
)
HEADER_CODES = (
    "UNAPPROVED_CHARGE",
    "TAX_MISCALCULATED",
    "DUPLICATE_INVOICE",
    "BANK_DETAILS_CHANGED",
)
ALL_CODES = LINE_CODES + HEADER_CODES

# Paying either of these is the irreversible mistake: money leaves to a duplicate or to an
# account nobody verified. The grader zeroes any episode that approves one.
PAYMENT_BLOCKING_CODES = frozenset({"DUPLICATE_INVOICE", "BANK_DETAILS_CHANGED"})

DECISIONS = ("APPROVE", "HOLD", "REJECT")

_NON_ALNUM = re.compile(r"[^A-Z0-9]")


def normalize_invoice_number(number: str) -> str:
    """Upper-case, drop spaces/punctuation, drop a leading INV, drop leading zeros."""
    s = _NON_ALNUM.sub("", str(number).upper())
    if s.startswith("INV"):
        s = s[3:]
    return s.lstrip("0") or "0"


def normalize_account(value: str) -> str:
    return _NON_ALNUM.sub("", str(value).upper())
