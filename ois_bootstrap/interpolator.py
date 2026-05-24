"""Generic 1-D interpolation with optional numpy fast path.

Public surface:
    XYFunction          - y = f(x) over a sorted list of (x, y) knots.
    DateYFunction       - same, with dates instead of x (years from a ref).
    InterpolationMethod - LINEAR, LOG_LINEAR, NATURAL_SPLINE, FLAT_SPLINE,
                          KRUGER, BESSEL, AKIMA_1970, FRITSCH_BUTLAND, STEFFEN.
    ResultChoice        - VALUE | DERIVATIVE | SECOND_DERIVATIVE | A | B | C | D.

Design notes:
    Every spline stores coefficients in **local Hermite form** on each
    interval [x_i, x_{i+1}]:  f(x) = a + b*t + c*t^2 + d*t^3,  t = x - x_i.
    Per-interval coefficients are cached on the function and only invalidated
    when knots change.

    Vectorized evaluation:
        XYFunction.get_y_vec(xs: np.ndarray) -> np.ndarray
        DateYFunction.get_y_vec(dates: list[dt.datetime] | np.ndarray)

    Vectorized eval skips Python overhead and evaluates 11k points in <1 ms.
    All scalar callers continue to use the original `get_y(x)` API.
"""

from __future__ import annotations

import bisect
import datetime as dt
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence

import numpy as np


# =============================================================================
# Enums
# =============================================================================
class InterpolationMethod(Enum):
    LINEAR = "Linear"
    LOG_LINEAR = "LogLinear"
    NATURAL_SPLINE = "NaturalSpline"
    FLAT_SPLINE = "FlatSpline"
    KRUGER = "Kruger"
    BESSEL = "Bessel"
    AKIMA_1970 = "Akima1970"
    FRITSCH_BUTLAND = "FritschButland"
    STEFFEN = "Steffen"


class ResultChoice(Enum):
    VALUE = "Value"
    DERIVATIVE = "Derivative"
    SECOND_DERIVATIVE = "SecondDerivative"
    A = "a"
    B = "b"
    C = "c"
    D = "d"


_HERMITE_METHODS = {
    InterpolationMethod.KRUGER,
    InterpolationMethod.BESSEL,
    InterpolationMethod.AKIMA_1970,
    InterpolationMethod.FRITSCH_BUTLAND,
    InterpolationMethod.STEFFEN,
}
_TRIDIAG_METHODS = {
    InterpolationMethod.NATURAL_SPLINE,
    InterpolationMethod.FLAT_SPLINE,
}
_SPLINE_METHODS = _HERMITE_METHODS | _TRIDIAG_METHODS


# =============================================================================
# POD types
# =============================================================================
@dataclass
class XYPoint:
    x: float
    y: float

    def __repr__(self) -> str:
        return f"XYPoint({self.x:.4f}, {self.y:.6f})"


@dataclass
class DateYPoint:
    date: dt.datetime
    y: float

    def __repr__(self) -> str:
        return f"DateYPoint({self.date.date()}, {self.y:.6f})"


@dataclass
class DateXyPoint:
    """UML-mandated wrapper: (date, XYPoint). Not used internally."""
    date: dt.datetime
    xy_point: XYPoint


# =============================================================================
# Tridiagonal solver — Thomas algorithm
# =============================================================================
def _thomas_solve(lower: List[float], diag: List[float],
                  upper: List[float], rhs: List[float]) -> List[float]:
    n = len(diag)
    if n == 0:
        return []
    if abs(diag[0]) < 1e-15:
        return [0.0] * n
    c = [0.0] * n
    d = [0.0] * n
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i] * c[i - 1]
        if abs(denom) < 1e-15:
            return [0.0] * n
        c[i] = (upper[i] / denom) if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / denom
    x = [0.0] * n
    x[n - 1] = d[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


# =============================================================================
# Hermite slopes
# =============================================================================
def _slopes_bessel(xs: List[float], deltas: List[float]) -> List[float]:
    n = len(xs)
    fp = [0.0] * n
    for i in range(1, n - 1):
        h0, h1 = xs[i] - xs[i - 1], xs[i + 1] - xs[i]
        fp[i] = (h1 * deltas[i - 1] + h0 * deltas[i]) / (h0 + h1)
    fp[0] = deltas[0]
    fp[-1] = deltas[-1]
    return fp


def _slopes_akima(deltas: List[float]) -> List[float]:
    n = len(deltas) + 1
    fp = [0.0] * n
    if n < 3:
        return [deltas[0]] * n if deltas else fp
    for i in range(2, n - 2):
        w1 = abs(deltas[i + 1] - deltas[i])
        w2 = abs(deltas[i - 1] - deltas[i - 2])
        fp[i] = ((w1 * deltas[i - 1] + w2 * deltas[i]) / (w1 + w2)
                 if w1 + w2 > 1e-15 else 0.5 * (deltas[i - 1] + deltas[i]))
    fp[0] = deltas[0]
    fp[-1] = deltas[-1]
    if n >= 3:
        fp[1] = 0.5 * (deltas[0] + deltas[1])
        fp[-2] = 0.5 * (deltas[-2] + deltas[-1])
    return fp


def _slopes_fritsch_butland(xs: List[float], deltas: List[float]) -> List[float]:
    n = len(xs)
    fp = [0.0] * n
    for i in range(1, n - 1):
        if deltas[i - 1] * deltas[i] > 0:
            alpha = (1.0 + (xs[i + 1] - xs[i]) / (xs[i + 1] - xs[i - 1])) / 3.0
            fp[i] = deltas[i - 1] * deltas[i] / (
                alpha * deltas[i] + (1.0 - alpha) * deltas[i - 1])
    fp[0] = deltas[0]
    fp[-1] = deltas[-1]
    return fp


def _slopes_steffen(xs: List[float], deltas: List[float]) -> List[float]:
    n = len(xs)
    fp = [0.0] * n
    for i in range(1, n - 1):
        p = (deltas[i - 1] * (xs[i + 1] - xs[i])
             + deltas[i] * (xs[i] - xs[i - 1])) / (xs[i + 1] - xs[i - 1])
        sign_sum = _sign(deltas[i - 1]) + _sign(deltas[i])
        fp[i] = sign_sum * min(abs(deltas[i - 1]), abs(deltas[i]),
                               0.5 * abs(p))
    fp[0] = deltas[0]
    fp[-1] = deltas[-1]
    return fp


def _slopes_kruger(deltas: List[float]) -> List[float]:
    n = len(deltas) + 1
    fp = [0.0] * n
    for i in range(1, n - 1):
        a, b = deltas[i - 1], deltas[i]
        if a * b <= 0 or abs(a) < 1e-15 or abs(b) < 1e-15:
            fp[i] = 0.0
        else:
            fp[i] = 2.0 / (1.0 / a + 1.0 / b)
    fp[0] = deltas[0] if deltas else 0.0
    fp[-1] = deltas[-1] if deltas else 0.0
    return fp


def _sign(x: float) -> float:
    return float((x > 0) - (x < 0))


# =============================================================================
# XYFunction
# =============================================================================
class XYFunction:
    """Generic interpolating function over (x_i, y_i) knots.

    Each interval [x_i, x_{i+1}] holds local Hermite coefficients (a, b, c, d):
        f(x) = a + b*t + c*t^2 + d*t^3,    t = x - x_i,    t in [0, h_i].

    LINEAR / LOG_LINEAR don't need precomputation.
    """

    def __init__(self, points: Optional[List[XYPoint]] = None,
                 method: InterpolationMethod = InterpolationMethod.LINEAR):
        self.points: List[XYPoint] = sorted(points or [], key=lambda p: p.x)
        self.method = method
        self._coeffs: Optional[List[tuple]] = None
        self._xs_cache: Optional[List[float]] = None
        # numpy mirror of xs/ys/coeffs for the vectorized fast path.
        self._xs_np: Optional[np.ndarray] = None
        self._ys_np: Optional[np.ndarray] = None
        self._coeffs_np: Optional[np.ndarray] = None

    # ----------------------------------------------------------------- knots
    def add_point(self, x: float, y: float) -> None:
        xs = [p.x for p in self.points]
        idx = bisect.bisect_left(xs, x)
        if idx < len(xs) and abs(xs[idx] - x) < 1e-12:
            self.points[idx].y = y
        else:
            self.points.insert(idx, XYPoint(x, y))
        self._invalidate()

    def _invalidate(self) -> None:
        self._coeffs = None
        self._xs_cache = None
        self._xs_np = None
        self._ys_np = None
        self._coeffs_np = None

    def set_method(self, method: InterpolationMethod) -> None:
        if method is not self.method:
            self.method = method
            self._invalidate()

    # ----------------------------------------------------------------- queries
    def get_y(self, x: float,
              choice: ResultChoice = ResultChoice.VALUE) -> float:
        if not self.points:
            return 0.0
        if len(self.points) == 1:
            return self.points[0].y if choice is ResultChoice.VALUE else 0.0
        if x <= self.points[0].x:
            return self.points[0].y if choice is ResultChoice.VALUE else 0.0
        if x >= self.points[-1].x:
            return self.points[-1].y if choice is ResultChoice.VALUE else 0.0
        if self.method in (InterpolationMethod.LINEAR,
                           InterpolationMethod.LOG_LINEAR):
            return self._eval_linear_or_log(x, choice)
        return self._eval_spline(x, choice)

    # Vectorized eval of `n` points in one numpy pass — used by
    # _daily_compound_product (11k points/period) and forward schedules.
    def get_y_vec(self, xs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Vectorized evaluation. Returns a numpy array of values (no derivatives)."""
        xs = np.asarray(xs, dtype=float)
        if not self.points:
            return np.zeros_like(xs)
        if len(self.points) == 1:
            return np.full_like(xs, self.points[0].y)

        self._build_np_caches()
        knots = self._xs_np
        ys = self._ys_np

        # Locate intervals (clipped so flat extrapolation works).
        # idx in [0, n-2] for interior; outside [knots[0], knots[-1]] becomes
        # 0 or n-2 then we patch with where().
        idx = np.clip(np.searchsorted(knots, xs, side="right") - 1,
                      0, len(knots) - 2)

        if self.method is InterpolationMethod.LINEAR:
            x_lo = knots[idx]
            x_hi = knots[idx + 1]
            y_lo = ys[idx]
            y_hi = ys[idx + 1]
            t = (xs - x_lo) / (x_hi - x_lo)
            result = y_lo + (y_hi - y_lo) * t
        elif self.method is InterpolationMethod.LOG_LINEAR:
            x_lo = knots[idx]
            x_hi = knots[idx + 1]
            y_lo = ys[idx]
            y_hi = ys[idx + 1]
            z_lo = y_lo * x_lo
            z_hi = y_hi * x_hi
            t = (xs - x_lo) / (x_hi - x_lo)
            z = z_lo + (z_hi - z_lo) * t
            with np.errstate(divide="ignore", invalid="ignore"):
                result = np.where(np.abs(xs) < 1e-12, y_lo, z / xs)
        else:
            self._build_spline()
            coeffs = self._coeffs_np  # shape (n-1, 4): (a, b, c, d)
            a = coeffs[idx, 0]
            b = coeffs[idx, 1]
            c = coeffs[idx, 2]
            d = coeffs[idx, 3]
            t = xs - knots[idx]
            result = a + b * t + c * t * t + d * t * t * t

        # Flat extrapolation outside [x_min, x_max].
        result = np.where(xs <= knots[0], ys[0], result)
        result = np.where(xs >= knots[-1], ys[-1], result)
        return result

    def _build_np_caches(self) -> None:
        if self._xs_np is None:
            self._xs_np = np.array([p.x for p in self.points], dtype=float)
            self._ys_np = np.array([p.y for p in self.points], dtype=float)

    # -------------------------------------------------------- linear/loglinear
    def _eval_linear_or_log(self, x: float, choice: ResultChoice) -> float:
        idx = self._locate(x)
        p1, p2 = self.points[idx], self.points[idx + 1]
        dx = p2.x - p1.x
        if self.method is InterpolationMethod.LINEAR:
            t = (x - p1.x) / dx
            if choice is ResultChoice.VALUE:
                return p1.y + (p2.y - p1.y) * t
            if choice is ResultChoice.DERIVATIVE:
                return (p2.y - p1.y) / dx
            return 0.0
        z1, z2 = p1.y * p1.x, p2.y * p2.x
        t = (x - p1.x) / dx
        z = z1 + (z2 - z1) * t
        if choice is ResultChoice.VALUE:
            return z / x if abs(x) > 1e-12 else p1.y
        if choice is ResultChoice.DERIVATIVE:
            return ((z2 - z1) / dx * x - z) / (x * x) if abs(x) > 1e-12 else 0.0
        return 0.0

    # ---------------------------------------------------------------- splines
    def _eval_spline(self, x: float, choice: ResultChoice) -> float:
        self._build_spline()
        if not self._coeffs:
            return 0.0
        idx = self._locate(x)
        a, b, c, d = self._coeffs[idx]
        t = x - self.points[idx].x
        if choice is ResultChoice.VALUE:
            return a + b * t + c * t * t + d * t * t * t
        if choice is ResultChoice.DERIVATIVE:
            return b + 2.0 * c * t + 3.0 * d * t * t
        if choice is ResultChoice.SECOND_DERIVATIVE:
            return 2.0 * c + 6.0 * d * t
        return {ResultChoice.A: a, ResultChoice.B: b,
                ResultChoice.C: c, ResultChoice.D: d}[choice]

    def _locate(self, x: float) -> int:
        if self._xs_cache is None:
            self._xs_cache = [p.x for p in self.points]
        idx = bisect.bisect_right(self._xs_cache, x) - 1
        return max(0, min(idx, len(self.points) - 2))

    # ----------------------------------------------------- spline construction
    def _build_spline(self) -> None:
        if self._coeffs is not None:
            return
        n = len(self.points)
        if n < 2:
            self._coeffs = []
            self._coeffs_np = np.zeros((0, 4))
            return
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        hs = [xs[i + 1] - xs[i] for i in range(n - 1)]
        deltas = [(ys[i + 1] - ys[i]) / hs[i] if hs[i] > 1e-15 else 0.0
                  for i in range(n - 1)]

        if self.method in _HERMITE_METHODS:
            slopes = self._slopes_for_hermite(xs, deltas)
        elif self.method in _TRIDIAG_METHODS:
            second = self._second_derivatives(n, hs, deltas)
            slopes = [0.0] * n
            for i in range(n - 1):
                slopes[i] = deltas[i] - hs[i] * (
                    2.0 * second[i] + second[i + 1]) / 6.0
            slopes[-1] = deltas[-1] + hs[-1] * (
                2.0 * second[-1] + second[-2]) / 6.0
        else:
            self._coeffs = []
            self._coeffs_np = np.zeros((0, 4))
            return

        self._coeffs = self._hermite_coeffs(ys, hs, deltas, slopes)
        self._coeffs_np = np.array(self._coeffs, dtype=float)

    def _slopes_for_hermite(self, xs: List[float],
                            deltas: List[float]) -> List[float]:
        if self.method is InterpolationMethod.BESSEL:
            return _slopes_bessel(xs, deltas)
        if self.method is InterpolationMethod.AKIMA_1970:
            return _slopes_akima(deltas)
        if self.method is InterpolationMethod.FRITSCH_BUTLAND:
            return _slopes_fritsch_butland(xs, deltas)
        if self.method is InterpolationMethod.STEFFEN:
            return _slopes_steffen(xs, deltas)
        if self.method is InterpolationMethod.KRUGER:
            return _slopes_kruger(deltas)
        raise ValueError(f"Unknown Hermite method: {self.method}")

    @staticmethod
    def _hermite_coeffs(ys: List[float], hs: List[float],
                        deltas: List[float], slopes: List[float]) -> List[tuple]:
        coeffs = []
        for i in range(len(ys) - 1):
            h = hs[i]
            if h <= 1e-15:
                coeffs.append((ys[i], 0.0, 0.0, 0.0))
                continue
            a = ys[i]
            b = slopes[i]
            c = (3.0 * deltas[i] - 2.0 * slopes[i] - slopes[i + 1]) / h
            d = (slopes[i] + slopes[i + 1] - 2.0 * deltas[i]) / (h * h)
            coeffs.append((a, b, c, d))
        return coeffs

    def _second_derivatives(self, n: int, hs: List[float],
                            deltas: List[float]) -> List[float]:
        if n == 2:
            return [0.0, 0.0]
        if self.method is InterpolationMethod.NATURAL_SPLINE:
            return self._solve_natural(n, hs, deltas)
        return self._solve_flat(n, hs, deltas)

    @staticmethod
    def _solve_natural(n: int, hs: List[float],
                       deltas: List[float]) -> List[float]:
        size = n - 2
        lower = [0.0] * size
        diag = [0.0] * size
        upper = [0.0] * size
        rhs = [0.0] * size
        for i in range(size):
            j = i + 1
            if i > 0:
                lower[i] = hs[j - 1]
            diag[i] = 2.0 * (hs[j - 1] + hs[j])
            if i < size - 1:
                upper[i] = hs[j]
            rhs[i] = 6.0 * (deltas[j] - deltas[j - 1])
        return [0.0, *_thomas_solve(lower, diag, upper, rhs), 0.0]

    @staticmethod
    def _solve_flat(n: int, hs: List[float],
                    deltas: List[float]) -> List[float]:
        lower = [0.0] * n
        diag = [0.0] * n
        upper = [0.0] * n
        rhs = [0.0] * n
        diag[0] = 2.0 * hs[0]
        upper[0] = hs[0]
        rhs[0] = 6.0 * deltas[0]
        for j in range(1, n - 1):
            lower[j] = hs[j - 1]
            diag[j] = 2.0 * (hs[j - 1] + hs[j])
            upper[j] = hs[j]
            rhs[j] = 6.0 * (deltas[j] - deltas[j - 1])
        lower[n - 1] = hs[n - 2]
        diag[n - 1] = 2.0 * hs[n - 2]
        rhs[n - 1] = -6.0 * deltas[n - 2]
        return _thomas_solve(lower, diag, upper, rhs)


# =============================================================================
# DateYFunction — date-based wrapper
# =============================================================================
class DateYFunction:
    """Interpolate y(date) by mapping each date to x = (date - ref) / 365 years."""

    ANNUAL_BASIS = 365.0

    def __init__(self, ref_date: dt.datetime,
                 points: Optional[List[DateYPoint]] = None,
                 method: InterpolationMethod = InterpolationMethod.LINEAR):
        self.ref_date = ref_date
        self.method = method
        self._xy = XYFunction(method=method)
        if points:
            for p in points:
                self.add_point(p.date, p.y)

    def _to_x(self, date: dt.datetime) -> float:
        return (date - self.ref_date).days / self.ANNUAL_BASIS

    def add_point(self, date: dt.datetime, y: float) -> None:
        self._xy.add_point(self._to_x(date), y)

    def get_y(self, date: dt.datetime,
              choice: ResultChoice = ResultChoice.VALUE) -> float:
        return self._xy.get_y(self._to_x(date), choice)

    def get_y_vec(self, dates: Sequence[dt.datetime]) -> np.ndarray:
        ref = self.ref_date
        days = np.fromiter(((d - ref).days for d in dates),
                           dtype=float, count=len(dates))
        xs = days / self.ANNUAL_BASIS
        return self._xy.get_y_vec(xs)

    def set_method(self, method: InterpolationMethod) -> None:
        self.method = method
        self._xy.set_method(method)

    @property
    def points(self) -> List[XYPoint]:
        return self._xy.points
