"""Exact decimal money helpers.

Every amount the generators write and every amount the graders check goes through `Decimal`, so a
ground-truth label never depends on binary floating-point rounding.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, DecimalException

CENT = Decimal("0.01")
# Largest magnitude a model-supplied amount may have (10**15). Anything beyond it is garbage, and
# rejecting it up front keeps later Decimal arithmetic from overflowing.
_MAX_ADJUSTED_EXPONENT = 15


def D(value: object) -> Decimal:
    """Coerce a JSON number, string or Decimal to Decimal without float artefacts."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("booleans are not amounts")
    if isinstance(value, float):
        return Decimal(repr(value))
    return Decimal(str(value))


def parse_amount(value: object) -> Decimal | None:
    """Coerce an amount from untrusted model output, or None if it is not a sane finite number.

    Graders run inside RL training loops, where a raised exception fails the step instead of
    scoring the completion 0. So this never raises: bools, non-numbers, NaN/Infinity and
    magnitudes past 10**15 all come back as None.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        amount = D(value)
    except (DecimalException, ValueError, TypeError):
        return None
    if not amount.is_finite() or (amount and amount.adjusted() > _MAX_ADJUSTED_EXPONENT):
        return None
    return amount


def money(value: object) -> Decimal:
    """Round half-up to cents, the convention the task policies state."""
    return D(value).quantize(CENT, rounding=ROUND_HALF_UP)


def as_number(value: object) -> float:
    """Render an amount for JSON documents (two decimals, as a number)."""
    return float(money(value))
