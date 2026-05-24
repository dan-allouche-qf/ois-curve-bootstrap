"""Interest-rate swap with FixedLeg and FloatingLeg (OIS structure).

For tenor <= 1Y : single accrual period.
For tenor >  1Y : annual accrual schedule.

Floating leg supports two valuation modes:
  - FloatCmpOis     : explicit daily forward compounding. Slow but the only
                      mode that respects ESTR forward rounding.
  - FloatCmpOisFast : DF telescoping shortcut N * (DF_s - DF_e). Algebraically
                      identical to FloatCmpOis when forwards are NOT rounded;
                      ~100x faster (vectorized via numpy).
"""

from __future__ import annotations

import datetime as dt
from enum import IntEnum
from typing import List, Tuple

import numpy as np
from dateutil.relativedelta import relativedelta

from .cashflow import DayCountBasis, InterestRateCashflow, RateType
from .yield_curve import YieldCurve


# =============================================================================
# Tenor parsing
# =============================================================================
def tenor_to_date(start_date: dt.datetime, tenor: str) -> dt.datetime:
    """Convert a tenor string ('6M', '5Y', '1W'…) to an end date.

    Supported units: D (days), W (weeks), M (months), Y (years).
    """
    s = tenor.strip().upper()
    if not s:
        raise ValueError("Empty tenor string")
    unit = s[-1]
    n = int(s[:-1])
    if unit == "D":
        return start_date + dt.timedelta(days=n)
    if unit == "W":
        return start_date + dt.timedelta(weeks=n)
    if unit == "M":
        return start_date + relativedelta(months=n)
    if unit == "Y":
        return start_date + relativedelta(years=n)
    raise ValueError(f"Unknown tenor format: {tenor!r}")


def tenor_to_years(tenor: str) -> float:
    """Approximate length of a tenor in years (used for schedule decisions)."""
    s = tenor.strip().upper()
    if not s:
        return 0.0
    unit = s[-1]
    n = int(s[:-1])
    return {"D": n / 365.0, "W": n / 52.0,
            "M": n / 12.0, "Y": float(n)}.get(unit, 0.0)


# =============================================================================
# Direction
# =============================================================================
class Direction(IntEnum):
    PAY = -1
    RCV = 1


# =============================================================================
# Period generation
# =============================================================================
def _annual_schedule(start: dt.datetime, end: dt.datetime,
                     tenor_years: float) -> List[Tuple[dt.datetime, dt.datetime]]:
    """List of (period_start, period_end). Single-period if tenor <= 1Y."""
    if tenor_years <= 1.0:
        return [(start, end)]
    periods = []
    period_start = start
    n_years = int(round(tenor_years))
    for y in range(1, n_years + 1):
        period_end = min(start + relativedelta(years=y), end)
        periods.append((period_start, period_end))
        period_start = period_end
        if period_end >= end:
            break
    return periods


# =============================================================================
# Legs
# =============================================================================
class Leg:
    """Base class — concrete legs override `pv`."""

    def __init__(self, swap: 'Swap', direction: Direction):
        self.swap = swap
        self.direction = direction
        self.not_exchange = False
        self.schedule: List[InterestRateCashflow] = []

    def pv(self, yc: YieldCurve) -> float:
        return 0.0


class FixedLeg(Leg):
    """Pays fixed rate on each accrual period."""

    def __init__(self, swap: 'Swap', direction: Direction = Direction.PAY):
        super().__init__(swap, direction)
        ty = (tenor_to_years(swap.tenor) if swap.tenor
              else (swap.end_date - swap.start_date).days / 365.0)
        self.schedule = [
            InterestRateCashflow(
                notional=swap.notional, rate_type=RateType.FIXED,
                fixed_rate=swap.fixed_rate, basis=swap.basis,
                start_date=ps, end_date=pe)
            for ps, pe in _annual_schedule(swap.start_date, swap.end_date, ty)
        ]

    def pv(self, yc: YieldCurve) -> float:
        return sum(cf.amount * yc.get_df(cf.p_date) for cf in self.schedule)


class FloatingLeg(Leg):
    """OIS-style floating leg (no spread). Switches between fast and slow PV."""

    def __init__(self, swap: 'Swap', direction: Direction = Direction.RCV):
        super().__init__(swap, direction)
        self.yc: YieldCurve = None  # populated during pv

    def pv(self, yc: YieldCurve) -> float:
        self.yc = yc
        ty = (tenor_to_years(self.swap.tenor) if self.swap.tenor
              else (self.swap.end_date - self.swap.start_date).days / 365.0)
        periods = _annual_schedule(self.swap.start_date, self.swap.end_date, ty)
        if self.swap.rate_type is RateType.FLOAT_COMPOUNDED_OIS:
            return sum(self._period_pv_slow(yc, ps, pe) for ps, pe in periods)
        return sum(self._period_pv_fast(yc, ps, pe) for ps, pe in periods)

    # -------------------------------------------------------------------- fast
    def _period_pv_fast(self, yc: YieldCurve,
                        start: dt.datetime, end: dt.datetime) -> float:
        return self.swap.notional * (yc.get_df(start) - yc.get_df(end))

    # -------------------------------------------------------------------- slow
    def _period_pv_slow(self, yc: YieldCurve,
                        start: dt.datetime, end: dt.datetime) -> float:
        product = self._daily_compound_product(yc, start, end)
        return self.swap.notional * (product - 1.0) * yc.get_df(end)

    # Vectorized via numpy: on the 30Y * 365 ≈ 11k-day grid, a scalar Python
    # loop runs in ~700 ms whereas the numpy form takes ~3 ms. When ESTR
    # rounding is OFF the daily product telescopes to DF_s/DF_e, so we
    # short-circuit and skip the per-day work entirely.
    def _daily_compound_product(self, yc: YieldCurve,
                                start: dt.datetime, end: dt.datetime) -> float:
        n_days = (end - start).days
        if n_days <= 0:
            return 1.0

        if not yc.round_ois_forwards:
            # Telescoping identity — exact and 1000x faster than the loop.
            return yc.get_df(start) / yc.get_df(end)

        # Rounded path: build a daily DF grid in numpy, derive forwards,
        # round, recompound.
        as_of_offset = (start - yc.as_of).days
        offsets = np.arange(n_days + 1, dtype=float) + as_of_offset
        dfs = yc.get_dfs_by_offset(offsets)
        denom = self.swap.basis.denominator
        # Daily forward over [d_i, d_{i+1}], with year fraction = 1/denom.
        fwds = (dfs[:-1] / dfs[1:] - 1.0) * denom
        fwds = np.round(fwds, 5)
        factors = 1.0 + fwds / denom
        return float(np.prod(factors))


# =============================================================================
# Swap
# =============================================================================
class Swap:
    """Vanilla OIS swap: fixed leg pays, floating leg receives."""

    def __init__(self, start_date: dt.datetime, end_date: dt.datetime,
                 notional: float, fixed_rate: float,
                 tenor: str = "", ccy: str = "EUR",
                 frequency: str = "1Y",
                 basis: DayCountBasis = DayCountBasis.ACT360,
                 rate_type: RateType = RateType.FLOAT_COMPOUNDED_OIS_FAST):
        self.start_date = start_date
        self.end_date = end_date
        self.notional = notional
        self.fixed_rate = fixed_rate
        self.tenor = tenor
        self.ccy = ccy
        self.frequency = frequency
        self.basis = basis
        self.rate_type = rate_type
        self.pay_leg = FixedLeg(self, Direction.PAY)
        self.rec_leg = FloatingLeg(self, Direction.RCV)

    def pv(self, yc: YieldCurve) -> float:
        return self.rec_leg.pv(yc) - self.pay_leg.pv(yc)
