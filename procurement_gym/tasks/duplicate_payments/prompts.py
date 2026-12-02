"""The written duplicate-payment policy. `solver.py` executes it exactly.

Change one and the other must change with it; the tests that compare solver output with the
generator's labels catch a drift between them.
"""

from __future__ import annotations

import json

POLICY = """\
You are an accounts-payable recovery auditor. You receive one company's ledger of supplier \
payments for a period, and its vendor master. Find every payment that paid a supplier invoice a \
second time, so the money can be recovered. Apply these rules exactly.

1. Same supplier. Two payments have the same supplier if they have the same vendor_id, or if \
their vendor records have the same tax_id (one supplier set up twice in the vendor master). \
Vendors with similar names but different tax_ids are different suppliers.
2. Invoice-number key. Upper-case the invoice number; remove every character that is not a letter \
or a digit; remove the leading run of letters (a series prefix such as INV or BILL); remove \
leading zeros. If nothing is left, the key is the number after the first two steps. Examples: \
"INV-004417" -> "4417", "#4417" -> "4417", "BILL/2026/0417" -> "20260417", "inv 0044o7" -> "44O7".
3. Same invoice. Two INVOICE payments are for the same supplier invoice if they have the same \
supplier, exactly the same amount, and keys that
   a. are equal; or
   b. have the same length and differ only by one swap of two adjacent characters ("4417" and \
"4471"); or
   c. have the same length and differ only at positions where the two characters are OCR \
look-alikes: 0 and O, 1 and I, 1 and L, 5 and S, 8 and B, 2 and Z ("4417" and "44I7").
   The entity, PO number, description and dates do not matter. Payments of the same invoice form \
one group, transitively: if A matches B and B matches C, then A, B and C are one group.
4. Credit notes. Take the CREDIT_NOTE rows in ledger order (payment_date, then payment_id). A \
credit note reverses an invoice when an INVOICE payment of the same supplier has a key equal to \
the key of the credit note's reference (rule 3a) and an amount exactly minus the credit note's \
amount. It then cancels the earliest payment in that payment's group (by payment_date, then \
payment_id) that was paid on or before the credit note's payment_date and is not already \
cancelled. A credit note that reverses no invoice cancels nothing.
5. Duplicates. In each group, ignore cancelled payments. If more than one payment remains, the \
earliest (by payment_date, then payment_id) is the original and every later one is a duplicate \
of it.
6. Nothing else is a duplicate. In particular these are not: recurring fees and instalments (same \
supplier and amount, different invoice numbers); the same invoice number from a different \
supplier; numbers that are transpositions of each other but have different amounts.

Answer with one JSON object and nothing after it. duplicate_of is the original payment, and \
total_recoverable is the sum of the duplicate payments' amounts (an empty list and 0 if there are \
none):
{"duplicates": [{"payment_id": "<duplicate>", "duplicate_of": "<original>"}], \
"total_recoverable": <number>}"""


def _rows(items: list[dict]) -> str:
    """A JSON array with one compact object per line. Null fields are left out: a hard ledger is
    over a hundred rows, and dropping them (with the separators' spaces) keeps it under ~9k tokens.
    """
    return (
        "[\n"
        + ",\n".join(
            json.dumps({k: v for k, v in item.items() if v is not None}, separators=(",", ":"))
            for item in items
        )
        + "\n]"
    )


def render_ledger(documents: dict) -> str:
    payments = documents["payments"]
    return (
        f"Company: {documents['company']}\n"
        f"Currency: {documents['currency']}\n"
        f"Period: {documents['period_start']} to {documents['period_end']}\n"
        f"Paying entities: {', '.join(documents['entities'])}\n\n"
        f"## Vendor master\n```json\n{_rows(documents['vendors'])}\n```\n\n"
        f"## Payments ({len(payments)}, in ledger order; null fields are left out)\n"
        f"```json\n{_rows(payments)}\n```"
    )


def single_turn_messages(documents: dict) -> list[dict]:
    return [
        {"role": "system", "content": POLICY},
        {
            "role": "user",
            "content": "Find the duplicate payments in this ledger.\n\n" + render_ledger(documents),
        },
    ]


def estimated_tokens(messages: list[dict]) -> int:
    """A rough prompt size: characters / 4."""
    return sum(len(m["content"]) for m in messages) // 4
