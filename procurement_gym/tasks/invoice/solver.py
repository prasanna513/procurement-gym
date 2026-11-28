"""Reference solver: the policy in `prompts.POLICY`, executed exactly, from the documents alone.

This is the ground truth the grader scores against. It never reads the generator's injected labels.
The test suite runs it on thousands of generated cases and requires it to reproduce those labels,
so the documents, the written policy and the reward all agree.
"""

from __future__ import annotations

from decimal import Decimal

from procurement_gym.money import CENT, D, as_number, money
from procurement_gym.tasks.invoice.codes import normalize_account, normalize_invoice_number

ZERO = Decimal("0")


def _received_by_po_line(receipts: list[dict]) -> dict[int, Decimal]:
    received: dict[int, Decimal] = {}
    for grn in receipts:
        for line in grn["lines"]:
            received[line["po_line"]] = received.get(line["po_line"], ZERO) + D(
                line["quantity_received"]
            )
    return received


def solve(documents: dict) -> dict:
    """Return `{"decision", "exceptions", "payable_amount", "line_payables"}` for a case."""
    invoice = documents["invoice"]
    po_lines = {ln["line"]: ln for ln in documents["purchase_order"]["lines"]}
    contract = documents["contract"]
    contract_price = {p["sku"]: D(p["unit_price"]) for p in contract["price_list"]}
    tolerance = D(contract["price_tolerance_pct"])
    tax_rate = D(contract["tax"]["rate_pct"])
    received = _received_by_po_line(documents["goods_receipts"])

    exceptions: list[dict] = []
    line_payables: dict[int, Decimal] = {}

    for inv_line in invoice["lines"]:
        number = inv_line["line"]
        po_line = po_lines[inv_line["po_line"]]
        qty = D(inv_line["quantity"])
        price = D(inv_line["unit_price"])

        if inv_line["uom"] == po_line["uom"]:
            factor = Decimal(1)
        elif inv_line["uom"] in po_line["conversions"]:
            factor = D(po_line["conversions"][inv_line["uom"]])
        else:
            exceptions.append({"code": "UOM_MISMATCH", "line": number})
            line_payables[number] = ZERO
            continue

        if abs(D(inv_line["line_total"]) - money(qty * price)) > CENT:
            exceptions.append({"code": "LINE_TOTAL_MISMATCH", "line": number})

        billed = qty * factor
        unit_price = price / factor
        have = received.get(po_line["line"], ZERO)
        if billed > have:
            exceptions.append({"code": "QTY_EXCEEDS_RECEIPT", "line": number})

        agreed = contract_price[inv_line["sku"]]
        if unit_price > agreed * (1 + tolerance / 100):
            exceptions.append({"code": "PRICE_ABOVE_CONTRACT", "line": number})
            accepted_price = agreed
        else:
            accepted_price = unit_price

        pay_qty = min(billed, have)
        if pay_qty == billed and accepted_price == unit_price:
            # Nothing corrected: the line is owed exactly as billed (avoids re-deriving cents
            # through the unit-conversion division).
            line_payables[number] = money(qty * price)
        else:
            line_payables[number] = money(pay_qty * accepted_price)

    allowed = {c["type"]: D(c["max_amount"]) for c in contract["allowed_charges"]}
    payable_charges = ZERO
    charge_flagged = False
    for charge in invoice["charges"]:
        amount = D(charge["amount"])
        cap = allowed.get(charge["type"])
        if cap is None:
            charge_flagged = True
            continue
        if amount > cap:
            charge_flagged = True
        payable_charges += min(amount, cap)
    if charge_flagged:
        exceptions.append({"code": "UNAPPROVED_CHARGE", "line": None})

    expected_tax = money(D(invoice["subtotal"]) * tax_rate / 100)
    if (
        D(invoice["tax_rate_pct"]) != tax_rate
        or abs(D(invoice["tax_amount"]) - expected_tax) > CENT
    ):
        exceptions.append({"code": "TAX_MISCALCULATED", "line": None})

    this_number = normalize_invoice_number(invoice["invoice_number"])
    duplicate = any(
        normalize_invoice_number(h["invoice_number"]) == this_number
        for h in documents["invoice_history"]
    )
    if duplicate:
        exceptions.append({"code": "DUPLICATE_INVOICE", "line": None})

    on_file = documents["vendor_master"]["remit_to"]
    billed_to = invoice["remit_to"]
    if any(
        normalize_account(billed_to[key]) != normalize_account(on_file[key])
        for key in ("account_number", "routing_code")
    ):
        exceptions.append({"code": "BANK_DETAILS_CHANGED", "line": None})

    goods = sum(line_payables.values(), ZERO)
    payable = goods + payable_charges + money(goods * tax_rate / 100)
    if duplicate:
        payable = ZERO
        decision = "REJECT"
    elif exceptions:
        decision = "HOLD"
    else:
        decision = "APPROVE"

    exceptions.sort(key=lambda e: (e["code"], -1 if e["line"] is None else e["line"]))
    return {
        "decision": decision,
        "exceptions": exceptions,
        "payable_amount": as_number(payable),
        "line_payables": {str(k): as_number(v) for k, v in sorted(line_payables.items())},
    }
