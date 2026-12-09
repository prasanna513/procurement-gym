"""Scripted policies that bound the reward and check it cannot be gamed by a shortcut.

A reward is only useful for RL if lazy strategies score badly. Each task gets a few:
approve everything, flag everything, a naive matcher that skips the subtle rules, greedy
heuristics, and the reference solver (which must score 1.0 by construction).
"""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from procurement_gym.money import D, as_number
from procurement_gym.tasks import early_payment, expense_audit, invoice
from procurement_gym.tasks.duplicate_payments import shortcuts as duplicate_payments_shortcuts
from procurement_gym.tasks.invoice.codes import HEADER_CODES, LINE_CODES

# ---- invoice exception triage -------------------------------------------------------------


def approve_everything(documents: dict) -> dict:
    total = documents["invoice"]["total"]
    return {"decision": "APPROVE", "exceptions": [], "payable_amount": total}


def flag_everything(documents: dict) -> dict:
    lines = [ln["line"] for ln in documents["invoice"]["lines"]]
    exceptions = [{"code": c, "line": n} for c in LINE_CODES for n in lines]
    exceptions += [{"code": c, "line": None} for c in HEADER_CODES]
    return {"decision": "REJECT", "exceptions": exceptions, "payable_amount": 0}


def naive_matcher(documents: dict) -> dict:
    """Two-way price/quantity match on face values: no unit conversion, no tolerance, and no
    duplicate, bank, tax or charge checks. Roughly what a first-pass rules engine does."""
    po = {ln["line"]: ln for ln in documents["purchase_order"]["lines"]}
    received: dict[int, Decimal] = defaultdict(Decimal)
    for grn in documents["goods_receipts"]:
        for ln in grn["lines"]:
            received[ln["po_line"]] += D(ln["quantity_received"])
    exceptions = []
    for ln in documents["invoice"]["lines"]:
        po_line = po[ln["po_line"]]
        if D(ln["quantity"]) > received[ln["po_line"]]:
            exceptions.append({"code": "QTY_EXCEEDS_RECEIPT", "line": ln["line"]})
        if D(ln["unit_price"]) > D(po_line["unit_price"]):
            exceptions.append({"code": "PRICE_ABOVE_CONTRACT", "line": ln["line"]})
    decision = "HOLD" if exceptions else "APPROVE"
    return {
        "decision": decision,
        "exceptions": exceptions,
        "payable_amount": documents["invoice"]["total"],
    }


def invoice_reference(documents: dict) -> dict:
    return invoice.solve(documents)


INVOICE_BASELINES = {
    "approve_everything": approve_everything,
    "flag_everything": flag_everything,
    "naive_matcher": naive_matcher,
    "reference_solver": invoice_reference,
}

# ---- early-payment run --------------------------------------------------------------------


def _plan(documents: dict, chosen: list[dict]) -> dict:
    return {
        "pay_now": [c["invoice_number"] for c in chosen],
        "total_cash_out": as_number(sum((c["cost"] for c in chosen), Decimal("0"))),
        "net_benefit": as_number(sum((c["net_benefit"] for c in chosen), Decimal("0"))),
    }


def _greedy(documents: dict, key, worthwhile_only: bool = False) -> dict:
    budget = D(documents["cash_available"])
    chosen, spent = [], Decimal("0")
    for cand in sorted(early_payment.eligible_invoices(documents), key=key):
        if worthwhile_only and cand["net_benefit"] <= 0:
            continue
        if spent + cand["cost"] <= budget:
            chosen.append(cand)
            spent += cand["cost"]
    return _plan(documents, chosen)


def pay_nothing(documents: dict) -> dict:
    return {"pay_now": [], "total_cash_out": 0, "net_benefit": 0}


def take_every_discount(documents: dict) -> dict:
    """Greedy by headline discount %, ignoring the cost of capital: 'a discount is a discount'."""
    return _greedy(
        documents, key=lambda c: (-(c["saving"] / (c["saving"] + c["cost"])), -c["saving"])
    )


def greedy_by_net_benefit(documents: dict) -> dict:
    """Right economics, greedy packing: the strongest heuristic short of the exact solver."""
    return _greedy(documents, key=lambda c: -c["net_benefit"], worthwhile_only=True)


def greedy_ignoring_status(documents: dict) -> dict:
    """The net-benefit greedy, but blind to invoice status, so it pays invoices on hold."""
    shadow = {
        **documents,
        "invoices": [{**inv, "status": "APPROVED"} for inv in documents["invoices"]],
    }
    return greedy_by_net_benefit(shadow)


EARLY_PAYMENT_BASELINES = {
    "pay_nothing": pay_nothing,
    "greedy_ignoring_status": greedy_ignoring_status,
    "take_every_discount": take_every_discount,
    "greedy_by_net_benefit": greedy_by_net_benefit,
    "reference_solver": early_payment.solve,
}

# ---- evaluation ---------------------------------------------------------------------------


def evaluate(task: str, seeds: range) -> dict[str, dict[str, float]]:
    """Mean reward per baseline, overall and per difficulty."""
    if task == "duplicate_payments":
        # The shortcut policies live with the task: they reuse its rule set with one rule off.
        return duplicate_payments_shortcuts.evaluate(seeds)
    if task == "expense_audit":
        return expense_audit.evaluate_single(seeds)
    if task in ("expense_statement", "expense_statement_agent"):
        return expense_audit.evaluate_statement(seeds)
    totals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for seed in seeds:
        if task == "invoice_exceptions":
            case = invoice.generate_case(seed)
            truth = invoice.solve(case.documents)
            for name, policy in INVOICE_BASELINES.items():
                reward = invoice.grade(policy(case.documents), truth).reward
                totals[name]["all"].append(reward)
                totals[name][case.difficulty].append(reward)
        elif task == "early_payment":
            run = early_payment.generate_case(seed)
            for name, policy in EARLY_PAYMENT_BASELINES.items():
                reward = early_payment.grade(policy(run.documents), run.documents).reward
                totals[name]["all"].append(reward)
                totals[name][run.difficulty].append(reward)
        else:
            raise ValueError(f"no baselines for task {task!r}")
    return {
        name: {split: round(sum(v) / len(v), 3) for split, v in by_split.items()}
        for name, by_split in totals.items()
    }
