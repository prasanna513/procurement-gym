"""Tools for the multi-turn variant: an agent fetches the documents it needs, one call at a time.

The handlers read from one case's documents. They return strings, including for a lookup that
finds nothing, so a wrong id is information the agent can act on rather than an exception.
"""

from __future__ import annotations

import json
from collections.abc import Callable

TOOL_SPECS: list[dict] = [
    {
        "name": "get_purchase_order",
        "description": "Fetch a purchase order: its lines, agreed prices and unit conversions.",
        "parameters": {"po_number": "The PO number printed on the invoice."},
    },
    {
        "name": "get_goods_receipts",
        "description": "List the goods receipts posted against a purchase order.",
        "parameters": {"po_number": "The PO number."},
    },
    {
        "name": "get_contract",
        "description": (
            "Fetch the supplier's contract: price list, price tolerance, tax rate and allowed "
            "charges."
        ),
        "parameters": {"supplier_id": "The supplier id printed on the invoice."},
    },
    {
        "name": "get_vendor_master",
        "description": "Fetch the vendor master record, including the remit-to bank account.",
        "parameters": {"supplier_id": "The supplier id."},
    },
    {
        "name": "get_invoice_history",
        "description": "List invoices previously received from the supplier.",
        "parameters": {"supplier_id": "The supplier id."},
    },
]


def openai_tools() -> list[dict]:
    """The tools in OpenAI chat-completions format."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": {
                    "type": "object",
                    "properties": {
                        name: {"type": "string", "description": desc}
                        for name, desc in spec["parameters"].items()
                    },
                    "required": list(spec["parameters"]),
                },
            },
        }
        for spec in TOOL_SPECS
    ]


def _same(a: object, b: object) -> bool:
    return str(a).strip().upper() == str(b).strip().upper()


def _dump(payload: object) -> str:
    return json.dumps(payload, indent=2)


def _by_po(documents: dict, po_number: str, found: Callable[[], object], what: str) -> str:
    if _same(po_number, documents["purchase_order"]["po_number"]):
        return _dump(found())
    return f"No {what} found for PO number {po_number!r}."


def _by_supplier(documents: dict, supplier_id: str, found: Callable[[], object], what: str) -> str:
    if _same(supplier_id, documents["vendor_master"]["supplier_id"]):
        return _dump(found())
    return f"No {what} found for supplier id {supplier_id!r}."


def call_tool(documents: dict, name: str, arguments: dict) -> str:
    """Run one tool against a case. Unknown tools and missing arguments come back as text."""
    spec = next((s for s in TOOL_SPECS if s["name"] == name), None)
    if spec is None:
        return f"Unknown tool {name!r}. Available: {', '.join(s['name'] for s in TOOL_SPECS)}."
    missing = [p for p in spec["parameters"] if not arguments.get(p)]
    if missing:
        return f"{name} needs argument(s): {', '.join(missing)}."
    if name == "get_purchase_order":
        return _by_po(
            documents,
            arguments["po_number"],
            lambda: documents["purchase_order"],
            "purchase order",
        )
    if name == "get_goods_receipts":
        receipts = documents["goods_receipts"]
        return _by_po(documents, arguments["po_number"], lambda: receipts, "purchase order")
    if name == "get_contract":
        return _by_supplier(
            documents, arguments["supplier_id"], lambda: documents["contract"], "contract"
        )
    if name == "get_vendor_master":
        return _by_supplier(
            documents,
            arguments["supplier_id"],
            lambda: documents["vendor_master"],
            "vendor record",
        )
    return _by_supplier(
        documents,
        arguments["supplier_id"],
        lambda: documents["invoice_history"],
        "invoice history",
    )
