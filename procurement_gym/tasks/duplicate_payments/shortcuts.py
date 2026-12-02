"""Shortcut policies that must score badly, and the evaluation that shows they do.

Each maps a ledger's documents to an answer. They are the lazy versions of the audit: flag
nothing; treat "same vendor, same amount" as a duplicate; match only identical numbers; match
numbers without checking amounts; ignore credit notes. A reward is only useful for RL if each of
these loses a clear share of it.
"""

from __future__ import annotations

from collections import defaultdict

from procurement_gym.money import D
from procurement_gym.tasks.duplicate_payments.generator import generate_case
from procurement_gym.tasks.duplicate_payments.grader import grade
from procurement_gym.tasks.duplicate_payments.solver import (
    INVOICE,
    Rules,
    build_answer,
    reference,
    solve,
)


def _ledger(documents: dict) -> list[dict]:
    return sorted(documents["payments"], key=lambda p: (p["payment_date"], p["payment_id"]))


def _first_seen_rule(documents: dict, key, invoices_only: bool) -> dict:
    """Every payment whose `key` was seen on an earlier payment is a duplicate of that one."""
    first: dict[object, str] = {}
    duplicates: dict[str, str] = {}
    for p in _ledger(documents):
        if invoices_only and p["document_type"] != INVOICE:
            continue
        k = key(p)
        if k in first:
            duplicates[p["payment_id"]] = first[k]
        else:
            first[k] = p["payment_id"]
    return build_answer(duplicates, documents)


def flag_nothing(documents: dict) -> dict:
    return {"duplicates": [], "total_recoverable": 0}


def same_vendor_same_amount(documents: dict) -> dict:
    """Any later payment with the same vendor_id and amount as an earlier one."""
    return _first_seen_rule(
        documents, lambda p: (p["vendor_id"], D(p["amount"])), invoices_only=False
    )


def exact_number_only(documents: dict) -> dict:
    """Same vendor_id and the identical printed invoice number: no normalising, no amounts."""
    return _first_seen_rule(
        documents, lambda p: (p["vendor_id"], p["invoice_number"]), invoices_only=True
    )


def fuzzy_number_any_amount(documents: dict) -> dict:
    """Every rule except rule 3's amount check."""
    return solve(documents, Rules(amount=False))


def ignore_credit_notes(documents: dict) -> dict:
    """Every rule except rule 4."""
    return solve(documents, Rules(credit_notes=False))


SHORTCUTS = {
    "flag_nothing": flag_nothing,
    "same_vendor_same_amount": same_vendor_same_amount,
    "exact_number_only": exact_number_only,
    "fuzzy_number_any_amount": fuzzy_number_any_amount,
    "ignore_credit_notes": ignore_credit_notes,
    "reference_solver": solve,
}


def evaluate(seeds: range) -> dict[str, dict[str, float]]:
    """Mean reward per shortcut, overall ("all") and per difficulty."""
    totals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for seed in seeds:
        case = generate_case(seed)
        truth = reference(case.documents)
        for name, policy in SHORTCUTS.items():
            reward = grade(policy(case.documents), truth).reward
            totals[name]["all"].append(reward)
            totals[name][case.difficulty].append(reward)
    return {
        name: {split: round(sum(v) / len(v), 3) for split, v in by_split.items()}
        for name, by_split in totals.items()
    }
