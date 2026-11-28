"""The written treasury policy for the early-payment run. `solver.py` executes it exactly."""

from __future__ import annotations

import json

POLICY = """\
You are a treasury analyst. Today you decide which supplier invoices to pay early.

- Terms "a/b Net c" mean a% off the invoice amount if it is paid within b days of the invoice \
date; otherwise the full amount is due c days after the invoice date. "Net c" carries no \
discount.
- An invoice may be paid early today only if its status is APPROVED and today is at most b days \
after its invoice date. The invoice date itself is day 0.
- Paying an invoice early today:
  saving      = amount x a/100, rounded to 2 decimals
  cost        = amount - saving (the cash that leaves today)
  days_early  = (invoice date + c days) - today
  carry_cost  = cost x cost_of_capital_pct/100 x days_early/365, rounded to 2 decimals
  net_benefit = saving - carry_cost
- The total cost of the invoices you pay today must not exceed cash_available.
- Choose the invoices that maximise the total net benefit. An invoice with a negative net benefit \
is not worth paying early.

Answer with one JSON object and nothing after it:
{"pay_now": ["<invoice_number>", ...], "total_cash_out": <number>, "net_benefit": <number>}"""


def single_turn_messages(documents: dict) -> list[dict]:
    body = json.dumps(documents, indent=2)
    return [
        {"role": "system", "content": POLICY},
        {"role": "user", "content": f"Plan today's early-payment run.\n\n```json\n{body}\n```"},
    ]
