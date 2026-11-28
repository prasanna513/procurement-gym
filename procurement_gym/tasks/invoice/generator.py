"""Synthetic invoice-review cases with injected, labelled defects and labelled decoys.

Generation is two-phase. First a fully consistent world is built: a contract, a PO priced from it,
goods receipts, and an invoice that bills exactly what was received. Then defects are injected,
each recorded with the invoice line it lands on. Decoys are look-alikes that a careless reviewer
flags but the policy accepts: an invoice billed in boxes against a PO in eaches, a price inside
the contract tolerance, a partial delivery billed correctly, an IBAN printed with spaces.

The injected labels are NOT the ground truth the grader uses. Ground truth comes from
`solver.solve`, which re-derives the answer from the documents alone; the test suite asserts the
two agree on every generated case. A disagreement is a generator or solver bug, never a label to
trust.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from procurement_gym import catalog
from procurement_gym.money import CENT, D, as_number, money
from procurement_gym.tasks.invoice.codes import HEADER_CODES, LINE_CODES, normalize_account

DEFECT_WEIGHTS = {
    "PRICE_ABOVE_CONTRACT": 18,
    "QTY_EXCEEDS_RECEIPT": 18,
    "UOM_MISMATCH": 8,
    "LINE_TOTAL_MISMATCH": 10,
    "UNAPPROVED_CHARGE": 14,
    "TAX_MISCALCULATED": 10,
    "DUPLICATE_INVOICE": 12,
    "BANK_DETAILS_CHANGED": 10,
}

LINE_DECOYS = ("UOM_CONVERSION", "PARTIAL_RECEIPT_BILLED_CORRECTLY", "PRICE_WITHIN_TOLERANCE")
HEADER_DECOYS = (
    "ALLOWED_FREIGHT",
    "SAME_AMOUNT_DIFFERENT_INVOICE",
    "BANK_DETAILS_REFORMATTED",
    "LINES_REORDERED",
    "SPLIT_DELIVERIES",
)
DECOYS = LINE_DECOYS + HEADER_DECOYS

DIFFICULTIES: dict[str, dict] = {
    "easy": {
        "lines": (1, 2),
        "defects": ((0, 1), (40, 60)),
        "decoys": ((0, 1), (60, 40)),
        "history": (2, 5),
        "po_only_line_prob": 0.0,
    },
    "medium": {
        "lines": (2, 4),
        "defects": ((0, 1, 2), (25, 45, 30)),
        "decoys": ((1, 2), (60, 40)),
        "history": (4, 10),
        "po_only_line_prob": 0.35,
    },
    "hard": {
        "lines": (3, 6),
        "defects": ((0, 1, 2, 3), (15, 30, 35, 20)),
        "decoys": ((2, 3), (50, 50)),
        "history": (8, 16),
        "po_only_line_prob": 0.6,
    },
}
DIFFICULTY_WEIGHTS = {"easy": 30, "medium": 40, "hard": 30}

_INVOICE_NUMBER_FORMATS = (
    lambda n: f"INV-{n:06d}",
    lambda n: f"INV{n}",
    lambda n: str(n),
    lambda n: f"INV {n}",
    lambda n: f"{n:07d}",
)
_BUYERS = ["Plant 2 Maintenance", "Central Stores", "Facilities", "Warehouse Ops", "Fleet Services"]


@dataclass
class GeneratedCase:
    case_id: str
    seed: int
    difficulty: str
    documents: dict
    injected_defects: list[dict]
    decoys: list[str]


@dataclass
class _Line:
    item: dict
    po_qty: int
    contract_price: Decimal
    inv_uom: str
    inv_qty: int
    inv_price: Decimal
    received: list[int]
    modifier: str | None = None
    line_total: Decimal | None = None
    po_line: int = 0

    def printed_total(self) -> Decimal:
        if self.line_total is not None:
            return self.line_total
        return money(self.inv_qty * self.inv_price)


def _weighted_sample(rng: random.Random, weights: dict[str, int], k: int) -> list[str]:
    pool = dict(weights)
    picked: list[str] = []
    for _ in range(min(k, len(pool))):
        choice = rng.choices(list(pool), weights=list(pool.values()))[0]
        picked.append(choice)
        del pool[choice]
    return picked


def _digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _letters(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(n))


def _bank_account(rng: random.Random, country: str) -> dict:
    bank = rng.choice(catalog.BANK_NAMES)
    if country == "US":
        return {
            "bank_name": bank,
            "account_number": _digits(rng, 10),
            "routing_code": _digits(rng, 9),
        }
    if country in ("DE", "NL"):
        if country == "DE":
            iban = "DE" + _digits(rng, 20)
        else:
            iban = "NL" + _digits(rng, 2) + _letters(rng, 4) + _digits(rng, 10)
        bic = _letters(rng, 4) + country + _letters(rng, 2)
        return {"bank_name": bank, "account_number": iban, "routing_code": bic}
    if country == "GB":
        sort_code = "-".join(_digits(rng, 2) for _ in range(3))
        return {"bank_name": bank, "account_number": _digits(rng, 8), "routing_code": sort_code}
    ifsc = _letters(rng, 4) + "0" + _digits(rng, 6)
    return {"bank_name": bank, "account_number": _digits(rng, 12), "routing_code": ifsc}


def _reformat(value: str) -> str:
    """Same account, printed differently: grouped in fours, or with its separators removed."""
    plain = normalize_account(value)
    if plain != value.upper():
        return plain
    return " ".join(plain[i : i + 4] for i in range(0, len(plain), 4))


def _quantity(rng: random.Random, item: dict, force_multiple: bool) -> int:
    conversions = item["conversions"]
    if conversions:
        factor = next(iter(conversions.values()))
        if force_multiple or rng.random() < 0.7:
            return factor * rng.randint(1, 8 if factor >= 50 else 12)
        return rng.randint(2, factor * 6)
    uom = item["uom"]
    if uom == "M":
        return 5 * rng.randint(2, 40)
    if uom == "KG":
        return rng.randint(5, 120)
    if uom == "HR":
        return rng.randint(2, 24)
    return rng.randint(2, 30)


def _unit_price(rng: random.Random, item: dict, scale: Decimal) -> Decimal:
    low, high = item["price"]
    return max(money(D(rng.uniform(low, high)) * scale), CENT)


def _split_receipt(rng: random.Random, quantity: int) -> list[int]:
    if quantity >= 2 and rng.random() < 0.5:
        first = rng.randint(1, quantity - 1)
        return [first, quantity - first]
    return [quantity]


def _corrupt_total(rng: random.Random, correct: Decimal) -> Decimal:
    """A plausible keying error: two adjacent digits transposed, or an amount off by a round sum."""
    candidates: list[Decimal] = []
    whole, frac = f"{correct:.2f}".split(".")
    for i in range(len(whole) - 1):
        if whole[i] != whole[i + 1] and not (i == 0 and whole[i + 1] == "0"):
            swapped = whole[:i] + whole[i + 1] + whole[i] + whole[i + 2 :]
            candidates.append(D(f"{swapped}.{frac}"))
    for delta in ("10", "100", "1000", "-10", "0.90"):
        candidates.append(correct + D(delta))
    valid = [c for c in candidates if c > 0 and abs(c - correct) > CENT]
    return money(rng.choice(valid))


def _apply_line_modifier(rng: random.Random, line: _Line, tolerance: Decimal) -> bool:
    """Mutate one invoice line. Returns False when a decoy cannot be expressed on this line."""
    mod = line.modifier
    limit = line.contract_price * (1 + tolerance / 100)
    if mod is None:
        return True
    if mod == "UOM_CONVERSION":
        unit, factor = rng.choice(sorted(line.item["conversions"].items()))
        if line.po_qty % factor:
            return False
        line.inv_uom = unit
        line.inv_qty = line.po_qty // factor
        line.inv_price = line.contract_price * factor
        return True
    if mod == "PARTIAL_RECEIPT_BILLED_CORRECTLY":
        if line.po_qty < 2:
            return False
        got = rng.randint(1, line.po_qty - 1)
        line.received = _split_receipt(rng, got)
        line.inv_qty = got
        return True
    if mod == "PRICE_WITHIN_TOLERANCE":
        bump = D(rng.uniform(0.2, 0.6)) * tolerance / 100
        candidate = money(line.contract_price * (1 + bump))
        if candidate <= line.contract_price:
            candidate = line.contract_price + CENT
        if candidate > limit:
            return False
        line.inv_price = candidate
        return True
    if mod == "PRICE_ABOVE_CONTRACT":
        over = tolerance + D(rng.randint(2, 15))
        candidate = money(line.contract_price * (1 + over / 100))
        while candidate <= limit:
            candidate += CENT
        line.inv_price = candidate
        return True
    if mod == "QTY_EXCEEDS_RECEIPT":
        variant = rng.choice(["short", "nothing_received", "over_billed"])
        if variant == "short" and line.po_qty >= 2:
            line.received = _split_receipt(rng, rng.randint(1, line.po_qty - 1))
        elif variant == "over_billed":
            line.inv_qty = line.po_qty + rng.randint(1, max(1, line.po_qty // 4))
        else:
            line.received = []
        return True
    if mod == "UOM_MISMATCH":
        accepted = {line.item["uom"], *line.item["conversions"]}
        line.inv_uom = rng.choice([u for u in catalog.UNIT_POOL if u not in accepted])
        return True
    if mod == "LINE_TOTAL_MISMATCH":
        line.line_total = _corrupt_total(rng, money(line.inv_qty * line.inv_price))
        return True
    raise ValueError(f"unknown line modifier {mod!r}")


def generate_case(seed: int, difficulty: str | None = None) -> GeneratedCase:
    rng = random.Random(f"invoice-exceptions/{seed}")
    if difficulty is None:
        names = list(DIFFICULTY_WEIGHTS)
        difficulty = rng.choices(names, weights=[DIFFICULTY_WEIGHTS[n] for n in names])[0]
    cfg = DIFFICULTIES[difficulty]

    regime = rng.choice(catalog.REGIMES)
    country = regime["country"]
    scale = D(regime["price_scale"])
    tolerance = D(rng.choice(["0", "1", "2", "5"]))
    tax_rate = D(rng.choice(regime["tax_rates"]))
    freight_cap = money(D(rng.randint(40, 250)) * scale) if rng.random() < 0.5 else None
    terms = rng.choice(catalog.PAYMENT_TERMS)["label"]

    counts, weights = cfg["defects"]
    defects = _weighted_sample(rng, DEFECT_WEIGHTS, rng.choices(counts, weights=weights)[0])
    counts, weights = cfg["decoys"]
    decoy_pool = [
        d
        for d in DECOYS
        if not (d == "PRICE_WITHIN_TOLERANCE" and tolerance == 0)
        and not (d == "ALLOWED_FREIGHT" and freight_cap is None)
    ]
    wanted_decoys = rng.sample(decoy_pool, min(len(decoy_pool), rng.choices(counts, weights)[0]))

    line_mods = [d for d in defects if d in LINE_CODES] + [
        d for d in wanted_decoys if d in LINE_DECOYS
    ]
    n_lines = max(rng.randint(*cfg["lines"]), len(line_mods))
    items = rng.sample(catalog.ITEMS, n_lines)
    unused = [it for it in catalog.ITEMS if it not in items]

    # Assign at most one modifier per line; a unit-conversion decoy needs a convertible item.
    mods: list[str | None] = [None] * n_lines
    for mod in sorted(line_mods, key=lambda m: m != "UOM_CONVERSION"):
        free = [i for i in range(n_lines) if mods[i] is None]
        if mod == "UOM_CONVERSION":
            convertible = [i for i in free if items[i]["conversions"]]
            if not convertible:
                spare = [it for it in unused if it["conversions"]]
                if not spare:
                    continue
                slot = rng.choice(free)
                replacement = rng.choice(spare)
                unused.remove(replacement)
                unused.append(items[slot])
                items[slot] = replacement
                convertible = [slot]
            mods[rng.choice(convertible)] = mod
        else:
            mods[rng.choice(free)] = mod

    lines: list[_Line] = []
    for item, mod in zip(items, mods, strict=True):
        qty = _quantity(rng, item, force_multiple=mod == "UOM_CONVERSION")
        price = _unit_price(rng, item, scale)
        line = _Line(
            item=item,
            po_qty=qty,
            contract_price=price,
            inv_uom=item["uom"],
            inv_qty=qty,
            inv_price=price,
            received=[qty],
            modifier=mod,
        )
        if not _apply_line_modifier(rng, line, tolerance):
            if mod in LINE_CODES:  # pragma: no cover - defects always apply
                raise AssertionError(f"defect {mod} did not apply")
            line.modifier = None
        lines.append(line)

    applied_decoys = [line.modifier for line in lines if line.modifier in LINE_DECOYS]

    # Split full deliveries across two goods receipts (a decoy: the sum is what counts).
    if "SPLIT_DELIVERIES" in wanted_decoys:
        splittable = [ln for ln in lines if ln.received == [ln.po_qty] and ln.po_qty >= 2]
        for ln in splittable:
            first = rng.randint(1, ln.po_qty - 1)
            ln.received = [first, ln.po_qty - first]
        if splittable:
            applied_decoys.append("SPLIT_DELIVERIES")

    # PO lines are numbered 10, 20, 30... and may include lines this invoice does not bill.
    po_only: list[_Line] = []
    if unused and rng.random() < cfg["po_only_line_prob"]:
        for item in rng.sample(unused, min(len(unused), rng.randint(1, 2))):
            qty = _quantity(rng, item, force_multiple=False)
            price = _unit_price(rng, item, scale)
            received = [qty] if rng.random() < 0.5 else []
            po_only.append(_Line(item, qty, price, item["uom"], qty, price, received))
            unused.remove(item)
    po_lines = lines + po_only
    rng.shuffle(po_lines)
    for i, ln in enumerate(po_lines):
        ln.po_line = 10 * (i + 1)

    invoice_lines = sorted(lines, key=lambda ln: ln.po_line)
    if "LINES_REORDERED" in wanted_decoys and len(invoice_lines) >= 2:
        original = list(invoice_lines)
        while invoice_lines == original:
            rng.shuffle(invoice_lines)
        applied_decoys.append("LINES_REORDERED")

    # Dates.
    po_date = date(2025, 1, 6) + timedelta(days=rng.randint(0, 600))
    grn_dates = [po_date + timedelta(days=rng.randint(3, 20))]
    grn_dates.append(grn_dates[0] + timedelta(days=rng.randint(2, 12)))
    invoice_date = grn_dates[-1] + timedelta(days=rng.randint(0, 7))
    valid_from = po_date - timedelta(days=rng.randint(30, 400))
    valid_to = valid_from + timedelta(days=365 * rng.randint(2, 3))

    # Charges.
    charges: list[dict] = []
    if "ALLOWED_FREIGHT" in wanted_decoys and freight_cap is not None:
        amount = money(freight_cap * D(rng.uniform(0.3, 0.95)))
        charges.append({"type": "FREIGHT", "amount": amount})
        applied_decoys.append("ALLOWED_FREIGHT")
    if "UNAPPROVED_CHARGE" in defects:
        variants = ["other_type"]
        if freight_cap is None:
            variants.append("freight_not_allowed")
        elif not charges:
            variants.append("freight_over_cap")
        variant = rng.choice(variants)
        if variant == "other_type":
            charge_type = rng.choice(catalog.UNAPPROVED_CHARGE_TYPES)
            charges.append({"type": charge_type, "amount": money(D(rng.randint(15, 120)) * scale)})
        elif variant == "freight_not_allowed":
            charges.append({"type": "FREIGHT", "amount": money(D(rng.randint(40, 200)) * scale)})
        else:
            assert freight_cap is not None
            amount = money(freight_cap * D(rng.uniform(1.15, 2.0)))
            charges.append({"type": "FREIGHT", "amount": max(amount, freight_cap + CENT)})

    # Totals, with an optional tax error.
    subtotal = sum((ln.printed_total() for ln in invoice_lines), Decimal("0"))
    invoice_tax_rate = tax_rate
    tax = money(subtotal * tax_rate / 100)
    if "TAX_MISCALCULATED" in defects:
        variant = rng.choice(["wrong_rate", "arithmetic"])
        if variant == "wrong_rate":
            rate = rng.choice([D(r) for r in catalog.WRONG_TAX_RATES if D(r) != tax_rate])
            wrong = money(subtotal * rate / 100)
            if abs(wrong - tax) > CENT:
                invoice_tax_rate, tax = rate, wrong
            else:
                variant = "arithmetic"
        if variant == "arithmetic":
            delta = money(D(rng.uniform(0.5, 25)) * scale)
            tax = tax - delta if (rng.random() < 0.5 and tax - delta >= 0) else tax + delta
    total = subtotal + sum((c["amount"] for c in charges), Decimal("0")) + tax

    # Supplier, bank details and invoice numbers.
    supplier_id = f"SUP-{rng.randint(10000, 99999)}"
    legal_name = (
        f"{rng.choice(catalog.SUPPLIER_PREFIXES)} {rng.choice(catalog.SUPPLIER_CORES)} "
        f"{regime['legal_suffix']}"
    )
    master_account = _bank_account(rng, country)
    remit_to = dict(master_account)
    if "BANK_DETAILS_CHANGED" in defects:
        replacement = _bank_account(rng, country)
        while normalize_account(replacement["account_number"]) == normalize_account(
            master_account["account_number"]
        ):
            replacement = _bank_account(rng, country)
        remit_to["account_number"] = replacement["account_number"]
        if rng.random() < 0.5:
            remit_to["bank_name"] = replacement["bank_name"]
            remit_to["routing_code"] = replacement["routing_code"]
    if "BANK_DETAILS_REFORMATTED" in wanted_decoys:
        remit_to["account_number"] = _reformat(remit_to["account_number"])
        remit_to["routing_code"] = _reformat(remit_to["routing_code"])
        applied_decoys.append("BANK_DETAILS_REFORMATTED")

    po_number = f"PO-45{rng.randint(10**7, 10**8 - 1)}"
    number = rng.randint(1000, 99999)
    fmt_index = rng.randrange(len(_INVOICE_NUMBER_FORMATS))
    invoice_number = _INVOICE_NUMBER_FORMATS[fmt_index](number)

    history: list[dict] = []
    used_numbers = {number}

    def _fresh_number() -> int:
        while True:
            candidate = rng.randint(1000, 99999)
            if candidate not in used_numbers:
                used_numbers.add(candidate)
                return candidate

    def _other_po() -> str:
        while True:
            other = f"PO-45{rng.randint(10**7, 10**8 - 1)}"
            if other != po_number:
                return other

    for _ in range(rng.randint(*cfg["history"])):
        history.append(
            {
                "invoice_number": rng.choice(_INVOICE_NUMBER_FORMATS)(_fresh_number()),
                "invoice_date": invoice_date - timedelta(days=rng.randint(10, 400)),
                "po_number": _other_po(),
                "total": money(D(rng.uniform(150, 20000)) * scale),
                "status": "PAID",
            }
        )
    if "DUPLICATE_INVOICE" in defects:
        other_formats = [
            f
            for i, f in enumerate(_INVOICE_NUMBER_FORMATS)
            if i != fmt_index and f(number) != invoice_number
        ]
        history.append(
            {
                "invoice_number": rng.choice(other_formats)(number),
                "invoice_date": invoice_date - timedelta(days=rng.randint(5, 45)),
                "po_number": po_number,
                "total": total,
                "status": "PAID",
            }
        )
    if "SAME_AMOUNT_DIFFERENT_INVOICE" in wanted_decoys:
        history.append(
            {
                "invoice_number": rng.choice(_INVOICE_NUMBER_FORMATS)(_fresh_number()),
                "invoice_date": invoice_date - timedelta(days=rng.randint(20, 200)),
                "po_number": _other_po(),
                "total": total,
                "status": "PAID",
            }
        )
        applied_decoys.append("SAME_AMOUNT_DIFFERENT_INVOICE")
    history.sort(key=lambda h: (h["invoice_date"], h["invoice_number"]), reverse=True)

    # Goods receipts: the first GRN carries each line's first delivery, the second the rest.
    receipts: list[dict] = []
    for index in range(2):
        grn_lines = [
            {"po_line": ln.po_line, "quantity_received": ln.received[index], "uom": ln.item["uom"]}
            for ln in sorted(po_lines, key=lambda ln: ln.po_line)
            if len(ln.received) > index
        ]
        if grn_lines:
            receipts.append(
                {
                    "grn_number": f"GRN-{rng.randint(100000, 999999)}",
                    "po_number": po_number,
                    "receipt_date": grn_dates[index].isoformat(),
                    "lines": grn_lines,
                }
            )

    price_list_items = [ln.item for ln in po_lines] + rng.sample(unused, min(len(unused), 2))
    price_of = {ln.item["sku"]: ln.contract_price for ln in po_lines}
    price_list = [
        {
            "sku": it["sku"],
            "description": it["description"],
            "uom": it["uom"],
            "unit_price": as_number(price_of.get(it["sku"]) or _unit_price(rng, it, scale)),
        }
        for it in sorted(price_list_items, key=lambda it: it["sku"])
    ]

    documents = {
        "invoice": {
            "invoice_number": invoice_number,
            "invoice_date": invoice_date.isoformat(),
            "supplier_id": supplier_id,
            "supplier_name": legal_name,
            "po_number": po_number,
            "currency": regime["currency"],
            "payment_terms": terms,
            "lines": [
                {
                    "line": k,
                    "po_line": ln.po_line,
                    "sku": ln.item["sku"],
                    "description": ln.item["description"],
                    "quantity": ln.inv_qty,
                    "uom": ln.inv_uom,
                    "unit_price": as_number(ln.inv_price),
                    "line_total": as_number(ln.printed_total()),
                }
                for k, ln in enumerate(invoice_lines, start=1)
            ],
            "charges": [
                {
                    "type": c["type"],
                    "description": catalog.CHARGE_DESCRIPTIONS[c["type"]],
                    "amount": as_number(c["amount"]),
                }
                for c in charges
            ],
            "subtotal": as_number(subtotal),
            "tax_rate_pct": float(invoice_tax_rate),
            "tax_amount": as_number(tax),
            "total": as_number(total),
            "remit_to": remit_to,
        },
        "purchase_order": {
            "po_number": po_number,
            "order_date": po_date.isoformat(),
            "supplier_id": supplier_id,
            "currency": regime["currency"],
            "requested_by": rng.choice(_BUYERS),
            "lines": [
                {
                    "line": ln.po_line,
                    "sku": ln.item["sku"],
                    "description": ln.item["description"],
                    "quantity": ln.po_qty,
                    "uom": ln.item["uom"],
                    "unit_price": as_number(ln.contract_price),
                    "conversions": dict(ln.item["conversions"]),
                }
                for ln in sorted(po_lines, key=lambda ln: ln.po_line)
            ],
        },
        "goods_receipts": receipts,
        "contract": {
            "contract_id": f"CTR-{rng.randint(100000, 999999)}",
            "supplier_id": supplier_id,
            "currency": regime["currency"],
            "valid_from": valid_from.isoformat(),
            "valid_to": valid_to.isoformat(),
            "payment_terms": terms,
            "price_tolerance_pct": float(tolerance),
            "tax": {"name": regime["tax_name"], "rate_pct": float(tax_rate)},
            "allowed_charges": (
                [{"type": "FREIGHT", "max_amount": as_number(freight_cap)}] if freight_cap else []
            ),
            "price_list": price_list,
        },
        "vendor_master": {
            "supplier_id": supplier_id,
            "legal_name": legal_name,
            "tax_id": f"{country}{_digits(rng, 9)}",
            "status": "ACTIVE",
            "payment_terms": terms,
            "remit_to": master_account,
        },
        "invoice_history": [
            {
                **h,
                "invoice_date": h["invoice_date"].isoformat(),
                "total": as_number(h["total"]),
            }
            for h in history
        ],
    }

    injected = [
        {"code": ln.modifier, "line": k}
        for k, ln in enumerate(invoice_lines, start=1)
        if ln.modifier in LINE_CODES
    ] + [{"code": code, "line": None} for code in defects if code in HEADER_CODES]

    return GeneratedCase(
        case_id=f"inv-{seed:07d}",
        seed=seed,
        difficulty=difficulty,
        documents=documents,
        injected_defects=sorted(injected, key=_exception_key),
        decoys=sorted(applied_decoys),
    )


def _exception_key(exc: dict) -> tuple:
    return (exc["code"], -1 if exc["line"] is None else exc["line"])


__all__ = ["DECOYS", "DEFECT_WEIGHTS", "DIFFICULTIES", "GeneratedCase", "generate_case"]
