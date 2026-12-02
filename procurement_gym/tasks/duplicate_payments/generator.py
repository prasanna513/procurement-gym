"""Synthetic paid-invoice ledgers with planted, labelled duplicate payments and labelled decoys.

Generation is two-phase, like the invoice task. First a consistent ledger: a vendor master in which
some suppliers are set up twice (two vendor ids, one tax id, slightly different names), invoice
number series printed in each supplier's own format, invoices paid 10 to 60 days after their date
from one of the company's paying entities, and the odd credit note. Then structure is planted on
top of it, each piece labelled:

- true duplicates, a second payment of an invoice already paid: an exact repeat (perhaps from
  another entity), the number keyed in another format, two digits transposed, a character misread
  by OCR, or the payment made again through the supplier's other vendor record;
- decoys, look-alikes the policy says are NOT duplicates: a recurring monthly fee, instalments on
  one PO, a credit note followed by a re-bill, one supplier's own numbers that are transpositions
  of each other at different amounts, the same number from another supplier, and a supplier whose
  name looks like another's but whose tax id differs.

Nothing matches by accident, by construction:
- every invoice gets an amount no other invoice in the ledger carries, so rule 3 (same supplier,
  same amount) can only pair payments the generator planted together;
- within one supplier, every invoice key has a different multiset of characters. An adjacent swap
  keeps the multiset, so two such keys are neither equal nor transpositions; and every OCR pair is
  a digit and a letter, so two all-digit keys are look-alikes only when equal. That keeps the
  shared-amount decoys (recurring fees, instalments) apart, and keeps every planted variant of a key
  away from the supplier's other keys. The one exemption is the transposition decoy, whose two
  keys share a multiset on purpose and whose amounts differ.

The labels are NOT the ground truth the grader uses. Ground truth comes from `solver.reference`,
which re-derives the answer from the documents alone; the test suite asserts the two agree on every
generated case, and that switching off any one rule changes the answer on exactly the cases that
carry the structure that rule exists for.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from procurement_gym import catalog
from procurement_gym.money import D, as_number, money

INVOICE = "INVOICE"
CREDIT_NOTE = "CREDIT_NOTE"

DUPLICATE_KINDS = (
    "EXACT_REPEAT",
    "REFORMATTED_NUMBER",
    "TRANSPOSED_NUMBER",
    "OCR_MISREAD",
    "SECOND_VENDOR_RECORD",
)
DECOY_KINDS = (
    "RECURRING_FEE",
    "INSTALMENTS",
    "CREDIT_AND_REBILL",
    "SEQUENTIAL_TRANSPOSITION",
    "SAME_NUMBER_OTHER_SUPPLIER",
    "SIMILAR_NAME_OTHER_SUPPLIER",
)

DIFFICULTIES: dict[str, dict] = {
    "easy": {
        "payments": (15, 25),
        "vendors": (6, 9),
        "months": (3, 5),
        "entities": (1, 2),
        "duplicates": ((1, 2), (65, 35)),
        "duplicate_kinds": {
            "EXACT_REPEAT": 45,
            "REFORMATTED_NUMBER": 40,
            "TRANSPOSED_NUMBER": 10,
            "SECOND_VENDOR_RECORD": 5,
        },
        "decoys": (1, 3),
        "decoy_kinds": {
            "RECURRING_FEE": 25,
            "INSTALMENTS": 15,
            "CREDIT_AND_REBILL": 20,
            "SEQUENTIAL_TRANSPOSITION": 15,
            "SAME_NUMBER_OTHER_SUPPLIER": 15,
            "SIMILAR_NAME_OTHER_SUPPLIER": 10,
        },
        "credit_notes": (0, 1),
    },
    "medium": {
        "payments": (35, 60),
        "vendors": (9, 15),
        "months": (5, 8),
        "entities": (2, 3),
        "duplicates": ((1, 2, 3), (40, 35, 25)),
        "duplicate_kinds": {
            "EXACT_REPEAT": 22,
            "REFORMATTED_NUMBER": 22,
            "TRANSPOSED_NUMBER": 20,
            "OCR_MISREAD": 18,
            "SECOND_VENDOR_RECORD": 18,
        },
        "decoys": (3, 6),
        "decoy_kinds": {
            "RECURRING_FEE": 20,
            "INSTALMENTS": 15,
            "CREDIT_AND_REBILL": 18,
            "SEQUENTIAL_TRANSPOSITION": 17,
            "SAME_NUMBER_OTHER_SUPPLIER": 15,
            "SIMILAR_NAME_OTHER_SUPPLIER": 15,
        },
        "credit_notes": (1, 2),
    },
    "hard": {
        "payments": (80, 120),
        "vendors": (16, 25),
        "months": (8, 12),
        "entities": (2, 4),
        "duplicates": ((2, 3, 4), (35, 40, 25)),
        "duplicate_kinds": {
            "EXACT_REPEAT": 12,
            "REFORMATTED_NUMBER": 18,
            "TRANSPOSED_NUMBER": 20,
            "OCR_MISREAD": 25,
            "SECOND_VENDOR_RECORD": 25,
        },
        "decoys": (6, 10),
        "decoy_kinds": {
            "RECURRING_FEE": 17,
            "INSTALMENTS": 14,
            "CREDIT_AND_REBILL": 17,
            "SEQUENTIAL_TRANSPOSITION": 18,
            "SAME_NUMBER_OTHER_SUPPLIER": 16,
            "SIMILAR_NAME_OTHER_SUPPLIER": 18,
        },
        "credit_notes": (2, 4),
    },
}
DIFFICULTY_WEIGHTS = {"easy": 30, "medium": 40, "hard": 30}
# Share of ledgers with decoys but no duplicate, so neither "flag nothing" nor "always flag
# something" can score well.
NO_DUPLICATE_RATE = 0.175

_EPOCH = date(2024, 1, 1)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_SUFFIX = {r["country"]: r["legal_suffix"] for r in catalog.REGIMES}
_ENTITY_POOLS = {
    "US": ("US01", "US02", "US03", "US04"),
    "DE": ("DE01", "DE02", "DE03", "NL01"),
    "NL": ("NL01", "NL02", "NL03", "DE01"),
    "GB": ("GB01", "GB02", "GB03", "GB04"),
    "IN": ("IN01", "IN02", "IN03", "IN04"),
}
_COMPANY_WORDS = ("Holdings", "Group", "Foods", "Logistics", "Manufacturing", "Retail Group")

_DESCRIPTIONS = {
    "Industrial Supply": ("Shop consumables", "Abrasives and cutting discs", "Hand tools"),
    "Fastener Works": ("Bolts and nuts, assorted", "Anchors and fixings", "Washers and screws"),
    "Safety Products": ("Gloves and eye protection", "Respirator cartridges", "Hi-vis workwear"),
    "Packaging": ("Stretch wrap and cartons", "Pallet labels", "Void fill and tape"),
    "Electrical Wholesale": ("Cable and conduit", "LED fittings", "Switchgear spares"),
    "Facility Services": ("Window cleaning", "Pest control visit", "Grounds maintenance"),
    "Tooling": ("Drill bits and taps", "Tool regrind", "Cutting inserts"),
    "Distribution": ("Inbound freight", "Pallet handling", "Courier charges"),
    "Maintenance Supply": ("Lubricants and grease", "Bearings and seals", "Belts and pulleys"),
    "Trading": ("Office supplies", "Canteen supplies", "Printer consumables"),
}
_SERVICES = (
    "Equipment rental",
    "Software subscription",
    "Cleaning contract",
    "Waste collection",
    "Security patrol",
    "Forklift lease",
    "Pallet storage",
    "Managed print service",
)
_PROJECTS = (
    "Forklift overhaul",
    "Racking installation",
    "Roof repair works",
    "Conveyor upgrade",
    "HVAC replacement",
    "LED retrofit",
    "Dock leveller refit",
)
_PARTIAL_CREDIT = (
    "Credit note - price adjustment",
    "Credit note - returned goods",
    "Credit note - short delivery",
    "Credit note - volume rebate",
)
_FULL_CREDIT = (
    "Credit note - invoice cancelled",
    "Credit note - billing error",
    "Credit note - reissue with corrected details",
)
_ABBREVIATIONS = {
    "Industrial Supply": "Ind. Supply",
    "Fastener Works": "Fastener Wks",
    "Safety Products": "Safety Prod.",
    "Packaging": "Pkg",
    "Electrical Wholesale": "Elec. Wholesale",
    "Facility Services": "Facility Svcs",
    "Tooling": "Tooling Co",
    "Distribution": "Distrib.",
    "Maintenance Supply": "Maint. Supply",
    "Trading": "Trading Co",
}

# How a supplier prints its invoice numbers. Each renders an invoice key (digits with no leading
# zero, or a misread copy of one) as printed. YEAR_SERIAL keys are the year then a 4-digit serial.
_STYLE_WEIGHTS = {
    "INV_PADDED": 25,
    "PLAIN": 20,
    "ZERO_PADDED": 10,
    "INV_SPACE": 10,
    "LETTER_SERIES": 15,
    "YEAR_SERIAL": 20,
}
_SERIES_LETTERS = "ACDEFGHKMRTW"  # no O, I, L, S, B or Z, which read as digits
# Other ways a clerk keys the same number. Every one keeps the key (rule 2).
_REKEYINGS: tuple[Callable[[str], str], ...] = (
    lambda k: k,
    lambda k: f"INV-{k.zfill(6)}",
    lambda k: f"INV{k}",
    lambda k: f"inv {k}",
    lambda k: k.zfill(8),
    lambda k: f"No. {k}",
    lambda k: f"#{k}",
)
_YEAR_REKEYINGS: tuple[Callable[[str], str], ...] = (
    lambda k: f"{k[:4]}/{k[4:]}",
    lambda k: f"BILL-{k[:4]}-{k[4:]}",
)
# Digit -> the characters OCR reads it as (rule 3c). Lower-case l upper-cases to L.
_MISREADS = {"0": ("O",), "1": ("I", "L", "l"), "2": ("Z",), "5": ("S",), "8": ("B",)}


@dataclass
class GeneratedLedger:
    case_id: str
    seed: int
    difficulty: str
    documents: dict
    labels: dict


def _shape(key: str) -> str:
    """The multiset of a key's characters. Equal keys and transpositions share it."""
    return "".join(sorted(key))


def _add_months(first_of_month: date, months: int) -> date:
    index = first_of_month.year * 12 + first_of_month.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def _swap_positions(key: str, forward_only: bool = False) -> list[int]:
    """Positions i in the last four characters where swapping key[i] and key[i + 1] changes the key
    without giving it a leading zero. `forward_only` keeps swaps that make the number larger."""
    positions = []
    for i in range(max(0, len(key) - 4), len(key) - 1):
        a, b = key[i], key[i + 1]
        if a == b or (i == 0 and b == "0") or (forward_only and a > b):
            continue
        positions.append(i)
    return positions


def _swap(key: str, i: int) -> str:
    return key[:i] + key[i + 1] + key[i] + key[i + 2 :]


def _misread_positions(key: str) -> list[int]:
    """Where OCR may misread a key: in its last four characters, never the first. A misread first
    character could join the series prefix (and be stripped) in a number printed without padding."""
    return [i for i in range(max(1, len(key) - 4), len(key)) if key[i] in _MISREADS]


@dataclass(eq=False)
class _Supplier:
    tax_id: str
    country: str
    prefix: str
    core: str
    suffix: str
    style: str
    letter: str
    base: int
    rate: float
    entity: str
    weight: float
    credit_serial: int
    records: list[tuple[str, str]] = field(default_factory=list)  # (vendor_id, name)
    shapes: set[str] = field(default_factory=set)

    def render(self, key: str) -> str:
        if self.style == "INV_PADDED":
            return f"INV-{key.zfill(6)}"
        if self.style == "ZERO_PADDED":
            return key.zfill(8)
        if self.style == "INV_SPACE":
            return f"INV {key}"
        if self.style == "LETTER_SERIES":
            return f"{self.letter}-{key}"
        if self.style == "YEAR_SERIAL":
            return f"BILL/{key[:4]}/{key[4:]}"
        return key

    def can_take(self, key: str) -> bool:
        return _shape(key) not in self.shapes

    def claim(self, key: str) -> None:
        self.shapes.add(_shape(key))

    def fresh_key(
        self,
        rng: random.Random,
        invoice_date: date,
        accept: Callable[[str], object] | None = None,
    ) -> str:
        """The next number in the series around this date, skipping any whose shape is taken."""
        bump = rng.randint(0, 3)
        while True:
            if self.style == "YEAR_SERIAL":
                serial = self.base + int(invoice_date.timetuple().tm_yday * self.rate) + bump
                key = f"{invoice_date.year}{serial:04d}"
            else:
                key = str(self.base + int((invoice_date - _EPOCH).days * self.rate) + bump)
            if self.can_take(key) and (accept is None or accept(key)):
                self.claim(key)
                return key
            bump += 1

    def pick_record(self, rng: random.Random) -> int:
        return 1 if len(self.records) > 1 and rng.random() < 0.25 else 0


@dataclass
class _Payment:
    supplier: _Supplier
    entity: str
    vendor_id: str
    document_type: str
    invoice_number: str
    invoice_date: date
    payment_date: date
    amount: Decimal  # negative for credit notes
    po_number: str | None
    reference: str | None
    description: str
    key: str | None  # the invoice key the generator meant (invoices only)


class _Ledger:
    def __init__(
        self, rng: random.Random, regime: dict, start: date, months: int, entities: list[str]
    ):
        self.rng = rng
        self.regime = regime
        self.scale = D(regime["price_scale"])
        self.start = start
        self.months = months
        self.end = _add_months(start, months) - timedelta(days=1)
        self.entities = entities
        self.suppliers: list[_Supplier] = []
        self.payments: list[_Payment] = []
        self.amounts: set[Decimal] = set()
        self.background: list[int] = []
        self.duplicates: list[dict] = []
        self.decoys: list[dict] = []
        self._vendor_ids: set[str] = set()
        self._tax_ids: set[str] = set()
        self._names: set[str] = set()
        self._pos: set[str] = set()
        self._second_record_used: list[_Supplier] = []

    # ---- reference data -------------------------------------------------------------------

    def _vendor_id(self) -> str:
        while True:
            vendor_id = f"V{self.rng.randint(10000, 99999)}"
            if vendor_id not in self._vendor_ids:
                self._vendor_ids.add(vendor_id)
                return vendor_id

    def _tax_id(self, country: str, near: str | None = None) -> str:
        """A new tax id; with `near`, one that differs from it in one or two digits only."""
        while True:
            if near is None:
                tax_id = f"{country}{self.rng.randint(10**8, 10**9 - 1)}"
            else:
                digits = list(near[2:])
                for i in self.rng.sample(range(len(digits)), self.rng.randint(1, 2)):
                    digits[i] = self.rng.choice([d for d in "0123456789" if d != digits[i]])
                tax_id = near[:2] + "".join(digits)
            if tax_id not in self._tax_ids:
                self._tax_ids.add(tax_id)
                return tax_id

    def _po(self) -> str:
        while True:
            po = f"PO-{self.rng.randint(1_000_000, 9_999_999)}"
            if po not in self._pos:
                self._pos.add(po)
                return po

    def _fresh_amount(self, kind: str = "invoice") -> Decimal:
        """An amount no other invoice in the ledger has (the root of 'no accidental matches')."""
        rng = self.rng
        while True:
            if kind == "fee":
                value = money(D(rng.randint(6, 160) * 25) * self.scale)
            elif kind == "project":
                value = money(D(round(rng.lognormvariate(8.4, 0.5), 2)) * self.scale)
            else:
                value = money(D(round(rng.lognormvariate(7.0, 1.0), 2)) * self.scale)
            if value >= 10 * self.scale and value not in self.amounts:
                self.amounts.add(value)
                return value

    def _partial_amount(self, of: Decimal) -> Decimal:
        while True:
            value = money(of * D(self.rng.uniform(0.04, 0.35)))
            if Decimal("0") < value < of and value not in self.amounts:
                self.amounts.add(value)
                return value

    def _name_variants(self, supplier: _Supplier) -> list[str]:
        """Names a clerk might give the same company. Used both for a supplier's second vendor
        record (same tax id) and for a look-alike supplier (different tax id), so the name never
        tells the two apart: only the tax id does."""
        p, c, s = supplier.prefix, supplier.core, supplier.suffix
        variants = [
            f"{p} {c}",
            f"{p} {c} {s}".upper(),
            f"{p} {c} Group {s}",
            f"{p} {c} & Co {s}",
            f"{p} {_ABBREVIATIONS[c]} {s}",
        ]
        return [v for v in variants if v not in self._names]

    def _add_record(self, supplier: _Supplier, name: str) -> None:
        supplier.records.append((self._vendor_id(), name))
        self._names.add(name)

    def _new_supplier(
        self, prefix: str, core: str, country: str, tax_id: str | None = None
    ) -> _Supplier:
        rng = self.rng
        style = rng.choices(list(_STYLE_WEIGHTS), weights=list(_STYLE_WEIGHTS.values()))[0]
        if style == "YEAR_SERIAL":
            base, rate = 1, rng.uniform(0.5, 10.0)
        else:
            digits = rng.choice((4, 5, 6))
            base, rate = (
                rng.randint(10 ** (digits - 1), 4 * 10 ** (digits - 1)),
                rng.uniform(0.2, 4.0),
            )
        supplier = _Supplier(
            tax_id=tax_id or self._tax_id(country),
            country=country,
            prefix=prefix,
            core=core,
            suffix=_SUFFIX[country],
            style=style,
            letter=rng.choice(_SERIES_LETTERS),
            base=base,
            rate=rate,
            entity=rng.choice(self.entities),
            weight=rng.uniform(0.3, 3.0),
            credit_serial=rng.randint(100, 5000),
        )
        self.suppliers.append(supplier)
        return supplier

    def build_vendor_master(
        self, target: int, second_records: int, lookalikes: int, company_prefix: str
    ) -> None:
        """Base suppliers with distinct names; some set up twice. Look-alike suppliers are added
        later by the decoys that need them, so they count towards `target` here."""
        rng = self.rng
        home = self.regime["country"]
        abroad = [c for c in _SUFFIX if c != home]
        extra = sum(rng.random() < 0.1 for _ in range(target))
        pool = [p for p in catalog.SUPPLIER_PREFIXES if p != company_prefix]
        n_base = max(5, min(len(pool), target - lookalikes - second_records - extra))
        for prefix in rng.sample(pool, n_base):
            core = rng.choice(catalog.SUPPLIER_CORES)
            country = home if rng.random() < 0.85 else rng.choice(abroad)
            supplier = self._new_supplier(prefix, core, country)
            self._add_record(supplier, f"{prefix} {core} {supplier.suffix}")
        for supplier in rng.sample(self.suppliers, min(n_base, second_records + extra)):
            self._add_record(supplier, rng.choice(self._name_variants(supplier)))

    # ---- payments ---------------------------------------------------------------------------

    def _business_day(self, day: date) -> date:
        day = min(max(day, self.start), self.end)
        while day.weekday() >= 5:
            day += timedelta(days=1)
        while day > self.end or day.weekday() >= 5:
            day -= timedelta(days=1)
        return day

    def _payment_day(self, margin: int = 0) -> date:
        """A business day in the period, at least `margin` days before its end."""
        span = (self.end - self.start).days - margin
        return self._business_day(self.start + timedelta(days=self.rng.randint(0, span)))

    def _later(self, day: date, low: int = 7, high: int = 75) -> date:
        """A business day `low`..`high` days after `day` (strictly after it, inside the period)."""
        return self._business_day(day + timedelta(days=self.rng.randint(low, high)))

    def _entity(self, supplier: _Supplier) -> str:
        return supplier.entity if self.rng.random() < 0.8 else self.rng.choice(self.entities)

    def _add(self, payment: _Payment) -> int:
        self.payments.append(payment)
        return len(self.payments) - 1

    def _new_invoice(
        self,
        supplier: _Supplier,
        *,
        record: int | None = None,
        payment_date: date | None = None,
        amount: Decimal | None = None,
        accept: Callable[[str], object] | None = None,
    ) -> int:
        rng = self.rng
        payment_date = payment_date or self._payment_day()
        invoice_date = payment_date - timedelta(days=rng.randint(10, 60))
        key = supplier.fresh_key(rng, invoice_date, accept)
        if record is None:
            record = supplier.pick_record(rng)
        return self._add(
            _Payment(
                supplier=supplier,
                entity=self._entity(supplier),
                vendor_id=supplier.records[record][0],
                document_type=INVOICE,
                invoice_number=supplier.render(key),
                invoice_date=invoice_date,
                payment_date=payment_date,
                amount=amount if amount is not None else self._fresh_amount(),
                po_number=self._po() if rng.random() < 0.6 else None,
                reference=None,
                description=rng.choice(_DESCRIPTIONS[supplier.core]),
                key=key,
            )
        )

    def _copy(self, index: int, **changes: object) -> int:
        """Another payment of the invoice at `index`, with the given fields changed."""
        original = self.payments[index]
        fields = {k: getattr(original, k) for k in original.__dataclass_fields__}
        fields.update(changes)
        return self._add(_Payment(**fields))

    def _rekey(self, payment: _Payment) -> str:
        """The same number keyed another way (rule 2 maps it to the same key)."""
        assert payment.key is not None
        rekeyings = _REKEYINGS + (
            _YEAR_REKEYINGS if payment.supplier.style == "YEAR_SERIAL" else ()
        )
        options = [f(payment.key) for f in rekeyings]
        return self.rng.choice([o for o in options if o != payment.invoice_number])

    def _credit_note(self, index: int, amount: Decimal, payment_date: date, full: bool) -> int:
        rng = self.rng
        invoice = self.payments[index]
        supplier = invoice.supplier
        supplier.credit_serial += rng.randint(1, 9)
        reference = invoice.invoice_number if rng.random() < 0.7 else self._rekey(invoice)
        note_date = max(payment_date - timedelta(days=rng.randint(1, 10)), invoice.invoice_date)
        return self._add(
            _Payment(
                supplier=supplier,
                entity=invoice.entity,
                vendor_id=invoice.vendor_id,
                document_type=CREDIT_NOTE,
                invoice_number=f"CN-{supplier.credit_serial:05d}",
                invoice_date=note_date,
                payment_date=payment_date,
                amount=-amount,
                po_number=invoice.po_number,
                reference=reference,
                description=rng.choice(_FULL_CREDIT if full else _PARTIAL_CREDIT),
                key=None,
            )
        )

    # ---- true duplicates --------------------------------------------------------------------

    def plant_duplicate(self, kind: str) -> None:
        rng = self.rng
        if kind == "SECOND_VENDOR_RECORD":
            twice = [s for s in self.suppliers if len(s.records) == 2]
            unused = [s for s in twice if s not in self._second_record_used]
            supplier = rng.choice(unused or twice)
            self._second_record_used.append(supplier)
            first_record = rng.randrange(2)
            repeat_record = 1 - first_record
        else:
            supplier = rng.choice(self.suppliers)
            first_record = repeat_record = supplier.pick_record(rng)

        accept: Callable[[str], object] | None = None
        if kind == "TRANSPOSED_NUMBER":
            accept = _swap_positions
        elif kind == "OCR_MISREAD":
            accept = _misread_positions
        first = self._new_invoice(
            supplier, record=first_record, payment_date=self._payment_day(margin=14), accept=accept
        )
        original = self.payments[first]
        key = original.key
        assert key is not None

        printed = original.invoice_number
        if kind == "REFORMATTED_NUMBER" or (kind == "SECOND_VENDOR_RECORD" and rng.random() < 0.5):
            printed = self._rekey(original)
        elif kind == "TRANSPOSED_NUMBER":
            key = _swap(key, rng.choice(_swap_positions(key)))
            printed = supplier.render(key)
        elif kind == "OCR_MISREAD":
            positions = _misread_positions(key)
            chars = list(key)
            count = 2 if len(positions) >= 2 and rng.random() < 0.2 else 1
            for i in rng.sample(positions, count):
                chars[i] = rng.choice(_MISREADS[chars[i]])
            printed = supplier.render("".join(chars))
            key = "".join(chars).upper()

        entity = original.entity
        if len(self.entities) > 1 and rng.random() < (0.4 if kind == "EXACT_REPEAT" else 0.2):
            entity = rng.choice([e for e in self.entities if e != original.entity])
        payment_date = self._later(original.payment_date)
        invoice_date = original.invoice_date
        if rng.random() < 0.3:  # a re-sent copy, dated later
            invoice_date = min(
                invoice_date + timedelta(days=rng.randint(5, 30)),
                payment_date - timedelta(days=3),
            )
        repeat = self._copy(
            first,
            entity=entity,
            vendor_id=supplier.records[repeat_record][0],
            invoice_number=printed,
            invoice_date=invoice_date,
            payment_date=payment_date,
            po_number=original.po_number if rng.random() < 0.7 else None,
            description=(
                original.description
                if rng.random() < 0.7
                else rng.choice(_DESCRIPTIONS[supplier.core])
            ),
            key=key,
        )
        self.duplicates.append(
            {
                "payment": repeat,
                "original": first,
                "kind": kind,
                "cross_entity": entity != original.entity,
            }
        )

    # ---- decoys -----------------------------------------------------------------------------

    def plant_decoy(self, kind: str) -> None:
        plant = {
            "RECURRING_FEE": self._recurring_fee,
            "INSTALMENTS": self._instalments,
            "CREDIT_AND_REBILL": self._credit_and_rebill,
            "SEQUENTIAL_TRANSPOSITION": self._sequential_transposition,
            "SAME_NUMBER_OTHER_SUPPLIER": self._same_number_other_supplier,
            "SIMILAR_NAME_OTHER_SUPPLIER": self._similar_name_other_supplier,
        }[kind]
        self.decoys.append({"kind": kind, **plant()})

    def _series(
        self,
        supplier: _Supplier,
        dates: list[tuple[date, date]],
        amount: Decimal,
        po: str | None,
        describe: Callable[[int, date], str],
    ) -> list[int]:
        """One supplier invoice per (invoice date, payment date), all for the same amount."""
        record = supplier.pick_record(self.rng)
        entity = self._entity(supplier)
        payments = []
        for n, (invoice_date, payment_date) in enumerate(dates):
            key = supplier.fresh_key(self.rng, invoice_date)
            payments.append(
                self._add(
                    _Payment(
                        supplier=supplier,
                        entity=entity,
                        vendor_id=supplier.records[record][0],
                        document_type=INVOICE,
                        invoice_number=supplier.render(key),
                        invoice_date=invoice_date,
                        payment_date=payment_date,
                        amount=amount,
                        po_number=po,
                        reference=None,
                        description=describe(n, invoice_date),
                        key=key,
                    )
                )
            )
        return payments

    def _recurring_fee(self) -> dict:
        rng = self.rng
        supplier = rng.choice(self.suppliers)
        count = rng.randint(3, min(6, self.months))
        first = rng.randint(-1, self.months - count)  # the series may start the month before
        day, lag = rng.randint(1, 5), rng.randint(20, 35)
        dates = []
        for month in range(first, first + count):
            invoice_date = _add_months(self.start, month) + timedelta(days=day - 1)
            lagged = invoice_date + timedelta(days=lag + rng.randint(-2, 2))
            dates.append((invoice_date, self._business_day(lagged)))
        service = rng.choice(_SERVICES)
        payments = self._series(
            supplier,
            dates,
            self._fresh_amount("fee"),
            self._po() if rng.random() < 0.5 else None,  # a blanket PO, or none
            lambda _, d: f"{service} - {_MONTHS[d.month - 1]} {d.year}",
        )
        return {"payments": payments}

    def _instalments(self) -> dict:
        rng = self.rng
        supplier = rng.choice(self.suppliers)
        count = rng.randint(2, min(4, self.months))
        first = rng.randint(0, self.months - count)
        dates = []
        for month in range(first, first + count):
            invoice_date = _add_months(self.start, month) + timedelta(days=rng.randint(0, 20))
            lagged = invoice_date + timedelta(days=rng.randint(14, 30))
            dates.append((invoice_date, self._business_day(lagged)))
        project = rng.choice(_PROJECTS)
        payments = self._series(
            supplier,
            dates,
            self._fresh_amount("project"),
            self._po(),
            lambda n, _: f"{project} - instalment {n + 1} of {count}",
        )
        return {"payments": payments}

    def _credit_and_rebill(self) -> dict:
        """Paid, credited in full, re-billed under the same number and paid again: one payment
        stands. Sometimes the re-bill is paid before the credit note posts; the credit note still
        cancels the earliest open payment, so the answer is the same."""
        rng = self.rng
        supplier = rng.choice(self.suppliers)
        first = self._new_invoice(supplier, payment_date=self._payment_day(margin=40))
        invoice = self.payments[first]
        if rng.random() < 0.25:
            rebill_date = self._later(invoice.payment_date, 3, 10)
            credit_date = self._later(rebill_date, 2, 15)
        else:
            credit_date = self._later(invoice.payment_date, 3, 20)
            rebill_date = self._later(credit_date, 1, 20)
        credit = self._credit_note(first, invoice.amount, credit_date, full=True)
        # The re-bill carries the re-issue date (the credit note's date) when it was issued before
        # being paid, otherwise the original invoice date.
        reissued = self.payments[credit].invoice_date
        rebill = self._copy(
            first,
            invoice_date=(
                reissued if reissued <= rebill_date and rng.random() < 0.5 else invoice.invoice_date
            ),
            payment_date=rebill_date,
        )
        return {"payments": [first, credit, rebill]}

    def _sequential_transposition(self) -> dict:
        rng = self.rng
        supplier = rng.choice(self.suppliers)
        first = self._new_invoice(
            supplier,
            payment_date=self._payment_day(margin=20),
            accept=lambda k: _swap_positions(k, forward_only=True),
        )
        invoice = self.payments[first]
        assert invoice.key is not None
        key = _swap(invoice.key, rng.choice(_swap_positions(invoice.key, forward_only=True)))
        # Same multiset of characters as `invoice.key`, already claimed: the one exemption.
        invoice_date = min(
            invoice.invoice_date + timedelta(days=rng.randint(3, 45)),
            self.end - timedelta(days=12),
        )
        second = self._add(
            _Payment(
                supplier=supplier,
                entity=self._entity(supplier),
                vendor_id=supplier.records[supplier.pick_record(rng)][0],
                document_type=INVOICE,
                invoice_number=supplier.render(key),
                invoice_date=invoice_date,
                payment_date=self._business_day(invoice_date + timedelta(days=rng.randint(10, 60))),
                amount=self._fresh_amount(),
                po_number=self._po() if rng.random() < 0.6 else None,
                reference=None,
                description=rng.choice(_DESCRIPTIONS[supplier.core]),
                key=key,
            )
        )
        return {"payments": [first, second]}

    def _number_shared_with(
        self, owner: _Supplier, other: _Supplier, same_amount: bool
    ) -> list[int]:
        """An invoice of `owner`, then a later invoice of `other` printed with the same number,
        for the same amount or a different one."""
        rng = self.rng
        first = self._new_invoice(
            owner, payment_date=self._payment_day(margin=14), accept=other.can_take
        )
        invoice = self.payments[first]
        assert invoice.key is not None
        other.claim(invoice.key)
        payment_date = self._later(invoice.payment_date)
        second = self._add(
            _Payment(
                supplier=other,
                entity=self._entity(other),
                vendor_id=other.records[other.pick_record(rng)][0],
                document_type=INVOICE,
                invoice_number=invoice.invoice_number,
                invoice_date=payment_date - timedelta(days=rng.randint(10, 60)),
                payment_date=payment_date,
                amount=invoice.amount if same_amount else self._fresh_amount(),
                po_number=self._po() if rng.random() < 0.6 else None,
                reference=None,
                description=rng.choice(_DESCRIPTIONS[other.core]),
                key=invoice.key,
            )
        )
        return [first, second]

    def _same_number_other_supplier(self) -> dict:
        owner, other = self.rng.sample(self.suppliers, 2)
        same_amount = self.rng.random() < 0.5
        payments = self._number_shared_with(owner, other, same_amount)
        return {"payments": payments, "same_amount": same_amount}

    def _similar_name_other_supplier(self) -> dict:
        rng = self.rng
        twin = rng.choice([s for s in self.suppliers if self._name_variants(s)])
        tax_id = self._tax_id(twin.country, near=twin.tax_id) if rng.random() < 0.5 else None
        lookalike = self._new_supplier(twin.prefix, twin.core, twin.country, tax_id=tax_id)
        self._add_record(lookalike, rng.choice(self._name_variants(twin)))
        return {"payments": self._number_shared_with(twin, lookalike, same_amount=True)}

    # ---- background -------------------------------------------------------------------------

    def add_background(self, count: int) -> None:
        weights = [s.weight for s in self.suppliers]
        for _ in range(count):
            supplier = self.rng.choices(self.suppliers, weights=weights)[0]
            self.background.append(self._new_invoice(supplier))

    def add_credit_notes(self, count: int) -> None:
        """Credit notes against ordinary invoices: mostly partial (they reverse nothing), now and
        then a full cancellation of an invoice paid once (it leaves nothing to repeat)."""
        rng = self.rng
        latest = self.end - timedelta(days=10)
        eligible = [i for i in self.background if self.payments[i].payment_date <= latest]
        for index in rng.sample(eligible, min(count, len(eligible))):
            invoice = self.payments[index]
            full = rng.random() < 0.2
            amount = invoice.amount if full else self._partial_amount(invoice.amount)
            self._credit_note(index, amount, self._later(invoice.payment_date, 3, 40), full=full)

    # ---- output -----------------------------------------------------------------------------

    def finish(self, company: str) -> tuple[dict, dict]:
        rng = self.rng
        # Random ids, so their order says nothing about how the ledger was built.
        ids = [f"PAY-{n:06d}" for n in rng.sample(range(100_000, 1_000_000), len(self.payments))]
        rows = []
        for pid, p in zip(ids, self.payments, strict=True):
            if p.invoice_date > p.payment_date or not self.start <= p.payment_date <= self.end:
                raise AssertionError(f"payment {pid} has inconsistent dates")  # pragma: no cover
            rows.append(
                {
                    "payment_id": pid,
                    "entity": p.entity,
                    "vendor_id": p.vendor_id,
                    "document_type": p.document_type,
                    "invoice_number": p.invoice_number,
                    "invoice_date": p.invoice_date.isoformat(),
                    "payment_date": p.payment_date.isoformat(),
                    "amount": as_number(p.amount),
                    "po_number": p.po_number,
                    "reference": p.reference,
                    "description": p.description,
                }
            )
        rows.sort(key=lambda r: (r["payment_date"], r["payment_id"]))
        vendors = sorted(
            (
                {"vendor_id": vendor_id, "name": name, "tax_id": s.tax_id, "country": s.country}
                for s in self.suppliers
                for vendor_id, name in s.records
            ),
            key=lambda v: v["vendor_id"],
        )
        documents = {
            "company": company,
            "currency": self.regime["currency"],
            "period_start": self.start.isoformat(),
            "period_end": self.end.isoformat(),
            "entities": list(self.entities),
            "vendors": vendors,
            "payments": rows,
        }
        labels = {
            "duplicates": sorted(
                (
                    {
                        "payment_id": ids[d["payment"]],
                        "duplicate_of": ids[d["original"]],
                        "kind": d["kind"],
                        "cross_entity": d["cross_entity"],
                    }
                    for d in self.duplicates
                ),
                key=lambda d: d["payment_id"],
            ),
            "decoys": [{**d, "payments": [ids[i] for i in d["payments"]]} for d in self.decoys],
            # The key each invoice was printed from, so the tests can check rule 2 on every one.
            "invoice_keys": {
                ids[i]: p.key for i, p in enumerate(self.payments) if p.document_type == INVOICE
            },
        }
        return documents, labels


def _draw_duplicate_kinds(rng: random.Random, cfg: dict, difficulty: str) -> list[str]:
    if rng.random() < NO_DUPLICATE_RATE:
        return []
    counts, weights = cfg["duplicates"]
    kinds_weights = cfg["duplicate_kinds"]
    kinds = rng.choices(
        list(kinds_weights), weights=list(kinds_weights.values()), k=rng.choices(counts, weights)[0]
    )
    hard_kinds = ("OCR_MISREAD", "SECOND_VENDOR_RECORD")
    if difficulty == "hard" and not any(k in hard_kinds for k in kinds):
        kinds[0] = rng.choice(hard_kinds)
    return kinds


def generate_case(seed: int, difficulty: str | None = None) -> GeneratedLedger:
    rng = random.Random(f"duplicate-payments/{seed}")
    if difficulty is None:
        names = list(DIFFICULTY_WEIGHTS)
        difficulty = rng.choices(names, weights=[DIFFICULTY_WEIGHTS[n] for n in names])[0]
    cfg = DIFFICULTIES[difficulty]

    regime = rng.choice(catalog.REGIMES)
    months = rng.randint(*cfg["months"])
    start = _add_months(date(2025, 1, 1), rng.randint(0, 17))
    entities = sorted(rng.sample(_ENTITY_POOLS[regime["country"]], rng.randint(*cfg["entities"])))
    company_prefix = rng.choice(catalog.SUPPLIER_PREFIXES)
    company = f"{company_prefix} {rng.choice(_COMPANY_WORDS)} {regime['legal_suffix']}"

    duplicate_kinds = _draw_duplicate_kinds(rng, cfg, difficulty)
    decoy_weights = cfg["decoy_kinds"]
    decoy_kinds = rng.choices(
        list(decoy_weights), weights=list(decoy_weights.values()), k=rng.randint(*cfg["decoys"])
    )

    ledger = _Ledger(rng, regime, start, months, entities)
    ledger.build_vendor_master(
        rng.randint(*cfg["vendors"]),
        second_records=duplicate_kinds.count("SECOND_VENDOR_RECORD"),
        lookalikes=decoy_kinds.count("SIMILAR_NAME_OTHER_SUPPLIER"),
        company_prefix=company_prefix,
    )
    for kind in decoy_kinds:
        ledger.plant_decoy(kind)
    for kind in duplicate_kinds:
        ledger.plant_duplicate(kind)
    credit_notes = rng.randint(*cfg["credit_notes"])
    target = rng.randint(*cfg["payments"])
    ledger.add_background(max(target - len(ledger.payments) - credit_notes, credit_notes + 3))
    ledger.add_credit_notes(credit_notes)

    documents, labels = ledger.finish(company)
    return GeneratedLedger(
        case_id=f"dup-{seed:07d}",
        seed=seed,
        difficulty=difficulty,
        documents=documents,
        labels=labels,
    )


__all__ = [
    "DECOY_KINDS",
    "DIFFICULTIES",
    "DUPLICATE_KINDS",
    "NO_DUPLICATE_RATE",
    "GeneratedLedger",
    "generate_case",
]
