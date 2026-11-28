"""Exact decimal money helpers.

Every amount the generators write and every amount the graders check goes through `Decimal`, so a
ground-truth label never depends on binary floating-point rounding.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def D(value: object) -> Decimal:
    """Coerce a JSON number, string or Decimal to Decimal without float artefacts."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("booleans are not amounts")
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(str(value))


def money(value: object) -> Decimal:
    """Round half-up to cents, the convention the task policies state."""
    return D(value).quantize(CENT, rounding=ROUND_HALF_UP)


def as_number(value: object) -> float:
    """Render an amount for JSON documents (two decimals, as a number)."""
    return float(money(value))
