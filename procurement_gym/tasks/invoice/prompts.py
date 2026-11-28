"""The written accounts-payable policy and the two prompt shapes built on it.

`solver.solve` is this policy executed exactly. Change one and the other must change with it; the
tests that compare solver output with the generator's labels catch a drift between them.
"""

from __future__ import annotations

import json

POLICY = """\
You are an accounts-payable analyst. You review one supplier invoice against the purchase order \
(PO), the goods receipts, the supplier contract, the vendor master record and the supplier's \
invoice history, and you decide whether it can be paid.

Report every exception that applies.

Line checks. Match each invoice line to its PO line through `po_line`.
1. UOM_MISMATCH: the invoice line's unit is neither the PO line's unit nor a unit listed in the PO \
line's `conversions`. Skip the other line checks for that line.
   A listed unit is converted, not flagged: `"conversions": {"BOX": 100}` means 1 BOX = 100 of the \
PO unit. Billed quantity in PO units = invoice quantity x factor; unit price in PO units = invoice \
unit price / factor.
2. LINE_TOTAL_MISMATCH: line_total differs from quantity x unit_price by more than 0.01.
3. QTY_EXCEEDS_RECEIPT: the billed quantity (in PO units) is more than the quantity received on \
that PO line, summed over all goods receipts.
4. PRICE_ABOVE_CONTRACT: the unit price (in PO units) is above the contract price list price x \
(1 + price_tolerance_pct / 100). A price above contract but inside the tolerance is accepted.

Header checks.
5. UNAPPROVED_CHARGE: a charge whose type is not in the contract's allowed_charges, or that is \
more than that charge's max_amount.
6. TAX_MISCALCULATED: the invoice's tax_rate_pct differs from the contract tax rate, or \
tax_amount differs from subtotal x contract tax rate by more than 0.01.
7. DUPLICATE_INVOICE: the supplier's invoice history already contains this invoice number. \
Compare numbers after upper-casing, removing spaces and punctuation, removing a leading "INV" and \
removing leading zeros, so "INV-004417" and "4417" are the same number. Equal amounts alone do \
not make a duplicate.
8. BANK_DETAILS_CHANGED: the invoice's remit-to account_number or routing_code differs from the \
vendor master after removing spaces and punctuation.

Decision.
- REJECT if DUPLICATE_INVOICE applies.
- Otherwise HOLD if any exception applies.
- Otherwise APPROVE.

Payable amount: what the buyer owes for this invoice under the PO, the receipts and the contract. \
Report it for every decision.
- Each line: min(billed quantity, received quantity), both in PO units, x the accepted unit price \
(the invoiced price in PO units when it passes check 4, otherwise the contract price). Use \
quantity and price, never the printed line_total. A UOM_MISMATCH line contributes 0. Round each \
line to 2 decimals.
- Plus each allowed charge, capped at its max_amount. Unapproved charge types contribute 0.
- Plus tax: contract tax rate x the sum of the line amounts (charges are not taxed), rounded to 2 \
decimals.
- If DUPLICATE_INVOICE applies, the payable amount is 0.

Answer with one JSON object and nothing after it:
{"decision": "APPROVE" | "HOLD" | "REJECT",
 "exceptions": [{"code": "<CODE>", "line": <invoice line number, or null for a header check>}],
 "payable_amount": <number>}"""

AGENT_INSTRUCTIONS = """\

You see the invoice first. Fetch everything else with the tools: the purchase order and its goods \
receipts by PO number, and the contract, vendor master and invoice history by supplier id. When \
you have what you need, reply with the JSON answer and no tool call."""

AGENT_SYSTEM_PROMPT = POLICY + AGENT_INSTRUCTIONS

_DOCUMENT_ORDER = (
    ("invoice", "Invoice"),
    ("purchase_order", "Purchase order"),
    ("goods_receipts", "Goods receipts"),
    ("contract", "Contract"),
    ("vendor_master", "Vendor master"),
    ("invoice_history", "Invoice history for this supplier"),
)


def _block(title: str, payload: object) -> str:
    return f"## {title}\n```json\n{json.dumps(payload, indent=2)}\n```"


def single_turn_messages(documents: dict) -> list[dict]:
    """Every document in the prompt; the model answers in one turn."""
    body = "\n\n".join(_block(title, documents[key]) for key, title in _DOCUMENT_ORDER)
    return [
        {"role": "system", "content": POLICY},
        {"role": "user", "content": f"Review this invoice.\n\n{body}"},
    ]


def agent_task(documents: dict) -> str:
    """The first user turn of the tool-use variant: the invoice only."""
    number = documents["invoice"]["invoice_number"]
    return f"Review supplier invoice {number}.\n\n" + _block("Invoice", documents["invoice"])


def agent_messages(documents: dict) -> list[dict]:
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": agent_task(documents)},
    ]
