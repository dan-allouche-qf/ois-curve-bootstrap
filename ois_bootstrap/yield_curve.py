"""Zero-coupon yield curve.

Stores a list of calibrated (date, ZC rate) points and exposes:
    get_rate(date)        - interpolated continuously-compounded ZC rate.
    get_df(date)          - DF = exp(-r * t),  t = (date - as_of) / 365.
    get_forward_rate      - simple forward over [d1, d2]; can be ESTR-rounded.
    get_dfs / get_rates   - **vectorized** versions for arrays of dates.
    arbitrage_check       - returns the indices where DF monotonicity is broken.

The curve owns the day-count basis used for forward rates, defaulting to
ACT/360 to match EUR ESTR conventions.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cashflow import DayCountBasis
from .config import QUALITY, SETTINGS
from .interpolator import (
    DateYFunction,
    InterpolationMethod,
)


# =============================================================================
# UML-mandated POD types
# =============================================================================
class Quote:
    """Market swap quote (tenor, par fixed rate)."""

    __slots__ = ("tenor", "rate")

    def __init__(self, tenor: str, rate: float):
        self.tenor = tenor
        self.rate = rate

    def __repr__(self) -> str:
        return f"Quote({self.tenor}, {self.rate:.4%})"


class ZeroCoupon:
    """A single (date, ZC rate, method) point on the curve."""

    __slots__ = ("date", "rate", "method")

    def __init__(self, date: dt.datetime, rate: float,
                 method: InterpolationMethod = InterpolationMethod.LINEAR):
        self.date = date
        self.rate = rate
        self.method = method

    def __repr__(self) -> str:
        return f"ZC({self.date.date()}, {self.rate:.4%}, {self.method.value})"


class YieldCurveInput:
    """Container for the inputs needed to build a curve (per UML diagram)."""

    def __init__(self, ccy: str, as_of: dt.datetime, start: dt.datetime,
                 notional: float = SETTINGS.DEFAULT_NOTIONAL,
                 frequency: str = "1Y",
                 basis: str = "ACT/360",
                 rate_type: str = "FloatCmpOis",
                 quotes: Optional[List[Quote]] = None):
        self.ccy = ccy
        self.as_of = as_of
        self.start = start
        self.notional = notional
        self.frequency = frequency
        self.basis = basis
        self.rate_type = rate_type
        self.quotes = quotes or []


# =============================================================================
# Quality reports
# =============================================================================
@dataclass
class ArbitrageReport:
    """Result of `arbitrage_check`."""
    is_arbitrage_free: bool
    violations: List[Tuple[int, dt.datetime, float, float]]  # (idx, date, df, df_prev)

    def __bool__(self) -> bool:
        return self.is_arbitrage_free


# =============================================================================
# YieldCurve
# =============================================================================
class YieldCurve:
    """Zero-coupon curve with pluggable interpolation.

    Convention: rates are continuously compounded with respect to a 365-day
    year fraction (DF = exp(-r * days/365)). Forward rates use the curve's
    `basis` (ACT/360 by default).

    Attributes:
        as_of: anchor date for time-to-maturity calculations.
        method: interpolation method applied to ZC rates.
        basis: day-count basis for forward rate denominators.
        round_ois_forwards: when True, every forward returned by
            `get_forward_rate` is rounded to the third decimal in percent
            (ECB ESTR convention).
    """

    ANNUAL_BASIS = SETTINGS.ANNUAL_BASIS

    def __init__(self, as_of: dt.datetime,
                 method: InterpolationMethod = InterpolationMethod.LINEAR,
                 basis: DayCountBasis = DayCountBasis.ACT360,
                 round_ois_forwards: bool = False):
        self.as_of = as_of
        self.method = method
        self.basis = basis
        self.round_ois_forwards = round_ois_forwards
        self._curve = DateYFunction(as_of, method=method)
        self._tenors: Dict[dt.datetime, str] = {}

    # ------------------------------------------------------------------ build
    def add_point(self, date: dt.datetime, rate: float, tenor: str = "") -> None:
        self._curve.add_point(date, rate)
        self._tenors[date] = tenor

    def set_method(self, method: InterpolationMethod) -> None:
        self.method = method
        self._curve.set_method(method)

    # --------------------------------------------------------- scalar queries
    def get_rate(self, date: dt.datetime) -> float:
        return self._curve.get_y(date)

    def get_df(self, date: dt.datetime) -> float:
        days = (date - self.as_of).days
        if days <= 0:
            return 1.0
        rate = self._curve.get_y(date)
        return math.exp(-rate * days / self.ANNUAL_BASIS)

    def get_forward_rate(self, date1: dt.datetime, date2: dt.datetime,
                         round_ois: Optional[bool] = None) -> float:
        if date2 <= date1:
            return 0.0
        df1 = self.get_df(date1)
        df2 = self.get_df(date2)
        if df2 <= 0.0:
            return 0.0
        yf = self.basis.year_fraction(date1, date2)
        if yf <= 0:
            return 0.0
        rate = (df1 / df2 - 1.0) / yf
        do_round = self.round_ois_forwards if round_ois is None else round_ois
        if do_round:
            rate = round(rate, 5)
        return rate

    # Vectorized queries — used by swap.slow_path and forward schedule.
    def get_rates(self, dates: Sequence[dt.datetime]) -> np.ndarray:
        return self._curve.get_y_vec(dates)

    def get_dfs(self, dates: Sequence[dt.datetime]) -> np.ndarray:
        """Vectorized DFs for an array of dates. NaN-free, t=0 → 1."""
        ref = self.as_of
        days = np.fromiter(((d - ref).days for d in dates),
                           dtype=float, count=len(dates))
        rates = self._curve.get_y_vec(dates)
        with np.errstate(over="ignore"):
            dfs = np.exp(-rates * days / self.ANNUAL_BASIS)
        # Past dates clamp to 1.0 (no discounting).
        return np.where(days <= 0, 1.0, dfs)

    def get_dfs_by_offset(self, day_offsets: np.ndarray) -> np.ndarray:
        """Faster variant when callers already have integer offsets from as_of."""
        offsets = np.asarray(day_offsets, dtype=float)
        xs = offsets / self.ANNUAL_BASIS
        rates = self._curve._xy.get_y_vec(xs)
        with np.errstate(over="ignore"):
            dfs = np.exp(-rates * xs)
        return np.where(offsets <= 0, 1.0, dfs)

    # ----------------------------------------------------------- diagnostics
    def arbitrage_check(self) -> ArbitrageReport:
        """Verify DF monotonicity at every calibrated pillar.

        Note: this only checks the pillars themselves. Some interpolations
        (NaturalSpline, FlatSpline) can produce DF non-monotonicity *between*
        pillars when the input rate term structure is humped — for that, run
        `arbitrage_check_dense`.
        """
        viol: List[Tuple[int, dt.datetime, float, float]] = []
        items = sorted(self._tenors.items(), key=lambda kv: kv[0])
        prev_df = 1.0
        for i, (date, _) in enumerate(items):
            df = self.get_df(date)
            if df > prev_df + QUALITY.DF_DECREASING_TOLERANCE:
                viol.append((i, date, df, prev_df))
            prev_df = df
        return ArbitrageReport(is_arbitrage_free=not viol, violations=viol)

    def arbitrage_check_dense(self, step_days: int = 7) -> ArbitrageReport:
        """Check DF monotonicity on a dense grid (default weekly).

        This catches splines that overshoot between pillars.
        """
        items = sorted(self._tenors.items(), key=lambda kv: kv[0])
        if not items:
            return ArbitrageReport(True, [])
        last = items[-1][0]
        n_steps = max(1, (last - self.as_of).days // step_days)
        offsets = np.arange(n_steps + 1) * step_days
        dfs = self.get_dfs_by_offset(offsets)
        viol: List[Tuple[int, dt.datetime, float, float]] = []
        for i in range(1, len(dfs)):
            if dfs[i] > dfs[i - 1] + QUALITY.DF_DECREASING_TOLERANCE:
                d = self.as_of + dt.timedelta(days=int(offsets[i]))
                viol.append((i, d, float(dfs[i]), float(dfs[i - 1])))
        return ArbitrageReport(is_arbitrage_free=not viol, violations=viol)

    # ----------------------------------------------------------------- meta
    @property
    def points(self):
        return self._curve.points

    def get_tenors(self) -> Dict[dt.datetime, str]:
        return self._tenors

    def __repr__(self) -> str:
        n = len(self._curve.points)
        return (f"YieldCurve(as_of={self.as_of.date()}, "
                f"method={self.method.value}, n={n})")
