"""Reference solver: the duplicate-payment policy in `prompts.POLICY`, executed exactly.

It works from the documents alone and never reads the generator's labels. The test suite runs it on
thousands of generated ledgers and requires it to reproduce the planted duplicates, so the
documents, the written policy and the reward all agree.

`Rules` lets single rules be switched off. The shortcut policies are the policy with one rule
missing, and the tests use the same switches to show that every rule decides some cases and no
others. The written policy is `POLICY_RULES`, with every rule on.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal

from procurement_gym.money import D, as_number

INVOICE = "INVOICE"
CREDIT_NOTE = "CREDIT_NOTE"

# Rule 3c: characters a scanner or a tired clerk reads as one another. Every pair is a digit and a
# letter, so two all-digit keys are look-alikes only when they are equal.
OCR_LOOKALIKES = frozenset(frozenset(pair) for pair in ("0O", "1I", "1L", "5S", "8B", "2Z"))

_NOT_ALNUM = re.compile(r"[^A-Z0-9]")
_SERIES_PREFIX = re.compile(r"^[A-Z]+")
ZERO = Decimal("0")


@dataclass(frozen=True)
class Rules:
    """Which of the policy's rules apply. `POLICY_RULES` (all on) is the written policy."""

    supplier: bool = True  # rule 1: a match needs the same supplier at all
    tax_id: bool = True  # rule 1: two vendor records with one tax_id are one supplier
    amount: bool = True  # rule 3: a match needs exactly the same amount
    transposition: bool = True  # rule 3b: one swap of two adjacent characters
    ocr: bool = True  # rule 3c: OCR look-alike characters
    credit_notes: bool = True  # rule 4: a full credit note cancels a payment


POLICY_RULES = Rules()


@dataclass(frozen=True)
class Findings:
    """What the policy concludes about one ledger.

    groups      same-invoice groups of two or more INVOICE payments, members in ledger order
    cancelled   payment_id -> the credit note that cancelled it
    duplicates  duplicate payment_id -> the original it repeats
    """

    groups: list[list[str]]
    cancelled: dict[str, str]
    duplicates: dict[str, str]


def invoice_key(number: object) -> str:
    """Rule 2. 'INV-004417' -> '4417'; 'BILL/2026/0417' -> '20260417'; 'inv 0044O7' -> '44O7'.

    Upper-case; keep letters and digits only; drop the leading run of letters (the series prefix);
    drop leading zeros. If nothing is left, the key is the letters-and-digits form ('INV-000' ->
    'INV000'), so two numbers made only of a prefix and zeros never collapse to one empty key.
    """
    cleaned = _NOT_ALNUM.sub("", str(number).upper())
    key = _SERIES_PREFIX.sub("", cleaned).lstrip("0")
    return key or cleaned


def keys_match(a: str, b: str, rules: Rules = POLICY_RULES) -> bool:
    """Rule 3's key test: equal, one adjacent swap apart, or apart only by OCR look-alikes."""
    if a == b:
        return True
    if len(a) != len(b):
        return False
    diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    if (
        rules.transposition
        and len(diff) == 2
        and diff[1] == diff[0] + 1
        and a[diff[0]] == b[diff[1]]
        and a[diff[1]] == b[diff[0]]
    ):
        return True
    return rules.ocr and all(frozenset((a[i], b[i])) in OCR_LOOKALIKES for i in diff)


def supplier_ids(documents: dict, rules: Rules = POLICY_RULES) -> dict[str, str]:
    """Rule 1: vendor_id -> the supplier it belongs to (its tax_id, under the policy)."""
    return {
        v["vendor_id"]: (f"tax:{v['tax_id']}" if rules.tax_id else f"vendor:{v['vendor_id']}")
        for v in documents["vendors"]
    }


def _supplier(payment: dict, suppliers: Mapping[str, str]) -> str:
    vendor_id = payment["vendor_id"]
    return suppliers.get(vendor_id, f"vendor:{vendor_id}")


def same_invoice(
    p: dict, q: dict, suppliers: Mapping[str, str], rules: Rules = POLICY_RULES
) -> bool:
    """Rule 3 for one pair of payments (`suppliers` from `supplier_ids`)."""
    if p["document_type"] != INVOICE or q["document_type"] != INVOICE:
        return False
    if rules.supplier and _supplier(p, suppliers) != _supplier(q, suppliers):
        return False
    if rules.amount and D(p["amount"]) != D(q["amount"]):
        return False
    return keys_match(invoice_key(p["invoice_number"]), invoice_key(q["invoice_number"]), rules)


def _ledger_order(payment: dict) -> tuple[str, str]:
    # ISO dates sort correctly as strings.
    return payment["payment_date"], payment["payment_id"]


def analyse(documents: dict, rules: Rules = POLICY_RULES) -> Findings:
    """Apply rules 1-5 to a ledger."""
    payments = sorted(documents["payments"], key=_ledger_order)
    suppliers = supplier_ids(documents, rules)
    invoices = [p for p in payments if p["document_type"] == INVOICE]
    by_id = {p["payment_id"]: p for p in invoices}
    keys = {pid: invoice_key(p["invoice_number"]) for pid, p in by_id.items()}
    amounts = {pid: D(p["amount"]) for pid, p in by_id.items()}

    def supplier_of(payment: dict) -> str | None:
        return _supplier(payment, suppliers) if rules.supplier else None

    # Rule 3. Only payments with the same supplier and amount can match, so compare within those
    # buckets; with a rule switched off the buckets widen accordingly.
    buckets: dict[tuple, list[str]] = {}
    for pid, p in by_id.items():
        bucket = (supplier_of(p), amounts[pid] if rules.amount else None)
        buckets.setdefault(bucket, []).append(pid)
    parent = {pid: pid for pid in by_id}

    def find(pid: str) -> str:
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    for members in buckets.values():
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if keys_match(keys[a], keys[b], rules):
                    parent[find(b)] = find(a)

    members_of: dict[str, list[str]] = {}
    for p in invoices:  # ledger order, so each group lists its members earliest first
        members_of.setdefault(find(p["payment_id"]), []).append(p["payment_id"])

    # Rule 4, credit notes in ledger order. A credit note reverses the invoice of the earliest
    # INVOICE payment with its supplier, its reference's key and minus its amount.
    cancelled: dict[str, str] = {}
    if rules.credit_notes:
        reversible: dict[tuple, str] = {}
        for pid, p in by_id.items():
            reversible.setdefault((supplier_of(p), keys[pid], amounts[pid]), pid)
        for note in payments:
            if note["document_type"] != CREDIT_NOTE or not note.get("reference"):
                continue
            reversed_payment = reversible.get(
                (supplier_of(note), invoice_key(note["reference"]), -D(note["amount"]))
            )
            if reversed_payment is None:
                continue
            open_payments = [
                pid
                for pid in members_of[find(reversed_payment)]
                if pid not in cancelled and by_id[pid]["payment_date"] <= note["payment_date"]
            ]
            if open_payments:
                cancelled[open_payments[0]] = note["payment_id"]

    # Rule 5.
    groups = [m for m in members_of.values() if len(m) >= 2]
    duplicates: dict[str, str] = {}
    for members in groups:
        remaining = [pid for pid in members if pid not in cancelled]
        for pid in remaining[1:]:
            duplicates[pid] = remaining[0]
    return Findings(groups=groups, cancelled=cancelled, duplicates=duplicates)


def build_answer(duplicates: Mapping[str, str], documents: dict) -> dict:
    """The public answer for a duplicate -> original map, duplicates sorted by payment_id."""
    amounts = {p["payment_id"]: p["amount"] for p in documents["payments"]}
    flagged = sorted(duplicates)
    return {
        "duplicates": [{"payment_id": pid, "duplicate_of": duplicates[pid]} for pid in flagged],
        "total_recoverable": as_number(sum((D(amounts[pid]) for pid in flagged), ZERO)),
    }


def solve(documents: dict, rules: Rules = POLICY_RULES) -> dict:
    """`{"duplicates": [...], "total_recoverable": x}`, worked out from the documents alone."""
    return build_answer(analyse(documents, rules).duplicates, documents)


def reference(documents: dict) -> dict:
    """The grading reference: the public answer plus what the grader needs to score links and
    weights, so a reward call never has to see the documents.

    groups       payment_id -> group id, for every payment in a same-invoice group of 2 or more
    amounts      payment_id -> amount, for every payment in the ledger
    payment_ids  every payment id in the ledger, sorted
    """
    findings = analyse(documents)
    groups = {pid: f"G{n}" for n, members in enumerate(findings.groups, start=1) for pid in members}
    return {
        **build_answer(findings.duplicates, documents),
        "groups": groups,
        "amounts": {p["payment_id"]: as_number(p["amount"]) for p in documents["payments"]},
        "payment_ids": sorted(p["payment_id"] for p in documents["payments"]),
    }
