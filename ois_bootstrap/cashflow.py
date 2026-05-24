"""Cashflow primitives.

A `Cashflow` is just (amount, currency, payment_date).
An `InterestRateCashflow` adds (notional, rate, basis, accrual period) and
computes its amount = notional * rate * year_fraction.

The `DayCountBasis` enum holds the only operation that is convention-dependent
(`year_fraction`) — every other module delegates to it instead of hard-coding
360 or 365.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum


class DayCountBasis(Enum):
    """Day count conventions used to convert calendar days to year fractions."""
    ACT360 = "ACT/360"
    ACT365 = "ACT/365"

    @property
    def denominator(self) -> float:
        return 360.0 if self is DayCountBasis.ACT360 else 365.0

    def year_fraction(self, start: dt.datetime, end: dt.datetime) -> float:
        return (end - start).days / self.denominator


class RateType(Enum):
    """Interest rate flavours supported by the floating leg.

    Attributes:
        FIXED: kept for completeness with the UML; not used in PV.
        FLOAT_CASH: kept for completeness with the UML; not used in PV.
        FLOAT_COMPOUNDED_OIS: daily forward compounding (slow but explicit;
            the only mode that respects ESTR forward rounding).
        FLOAT_COMPOUNDED_OIS_FAST: DF telescoping shortcut N*(DF_s - DF_e),
            algebraically identical to FLOAT_COMPOUNDED_OIS when forwards are
            NOT rounded. Roughly two orders of magnitude faster.
    """
    FIXED = "Fixed"
    FLOAT_CASH = "FloatCash"
    FLOAT_COMPOUNDED_OIS = "FloatCmpOis"
    FLOAT_COMPOUNDED_OIS_FAST = "FloatCmpOisFast"


class Cashflow:
    """A single payment: `amount` paid on `p_date` in `ccy`."""

    __slots__ = ("amount", "ccy", "p_date")

    def __init__(self, amount: float, p_date: dt.datetime, ccy: str = "EUR"):
        self.amount = amount
        self.ccy = ccy
        self.p_date = p_date

    def __repr__(self) -> str:
        return f"CF({self.amount:,.2f} {self.ccy}, {self.p_date.date()})"


class InterestRateCashflow(Cashflow):
    """Interest accrued from `start_date` to `end_date` on `notional` at `fixed_rate`."""

    __slots__ = ("notional", "rate_type", "fixed_rate", "basis",
                 "start_date", "end_date")

    def __init__(self, notional: float, rate_type: RateType,
                 fixed_rate: float, basis: DayCountBasis,
                 start_date: dt.datetime, end_date: dt.datetime,
                 ccy: str = "EUR"):
        self.notional = notional
        self.rate_type = rate_type
        self.fixed_rate = fixed_rate
        self.basis = basis
        self.start_date = start_date
        self.end_date = end_date
        amount = notional * fixed_rate * basis.year_fraction(start_date, end_date)
        super().__init__(amount, end_date, ccy)

    def day_count_fraction(self) -> float:
        return self.basis.year_fraction(self.start_date, self.end_date)

    def __repr__(self) -> str:
        return (f"IRCashflow({self.rate_type.value}, "
                f"{self.notional:,.0f}, {self.fixed_rate:.4%}, "
                f"{self.start_date.date()} -> {self.end_date.date()}, "
                f"amount={self.amount:,.2f})")
