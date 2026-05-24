"""Generic 1-D root solver f(x) = 0.

Public surface:
    SolvingMethod  - BISECTION | NEWTON (secant) | BRENT (parabolic + adaptive).
    RootSolver     - takes f as a Callable, exposes .solve() and .history.

Each iteration is recorded as a dict so the GUI can display the convergence
trace. Convention enforced: f(x1) <= 0 <= f(x2).

Adaptive bracket
----------------
If the user-supplied bracket happens to lie on one side of the root, a
naive solver raises "no sign change found". The implementation expands
the bracket geometrically before scanning, which lets it cope with
negative rates (typical EUR market between 2014-2022) without the
caller having to know the rough sign of the answer.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from .config import LOGGER, SETTINGS

_LOG = LOGGER.getChild("root_solver")


class SolvingMethod(Enum):
    BISECTION = "Bisection"
    NEWTON = "Newton"   # secant method, kept under the historical PDF name
    BRENT = "Brent"     # parabolic + adaptive bisection fallback


class RootSolver:
    """Find x such that f(x) = 0 inside [lower_bound, upper_bound]."""

    DEFAULT_MAX_ITER = SETTINGS.MAX_ITER
    BRACKET_EXPANSIONS = 4   # how many times to widen [lo, hi] before scanning

    def __init__(self,
                 f: Callable[[float], float],
                 method: SolvingMethod = SolvingMethod.BRENT,
                 param: object = None,
                 precision_x: float = SETTINGS.PRECISION_X,
                 precision_y: float = SETTINGS.PRECISION_Y,
                 lower_bound: float = -0.05,
                 upper_bound: float = 0.15,
                 max_iter: Optional[int] = None):
        self.f = f
        self.method = method
        self.param = param
        self.precision_x = precision_x
        self.precision_y = precision_y
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.max_iter = max_iter or self.DEFAULT_MAX_ITER
        self.history: List[Dict] = []

    # =========================================================================
    # Driver
    # =========================================================================
    def solve(self) -> float:
        self.history = []

        x1, x2 = self.lower_bound, self.upper_bound
        f1, f2 = self.f(x1), self.f(x2)

        if abs(f1) < self.precision_y:
            return x1
        if abs(f2) < self.precision_y:
            return x2

        if f1 * f2 > 0:
            x1, f1, x2, f2 = self._adaptive_bracket(x1, f1, x2, f2)

        if f1 > 0:
            x1, x2, f1, f2 = x2, x1, f2, f1

        if self.method is SolvingMethod.BISECTION:
            return self._bisection(x1, f1, x2, f2)
        if self.method is SolvingMethod.NEWTON:
            return self._secant(x1, f1, x2, f2)
        return self._brent(x1, f1, x2, f2)

    # Geometric bracket expansion before a fine linear scan. Robust to
    # negative rates and to quotes far from the initial guess.
    def _adaptive_bracket(self, x1: float, f1: float,
                          x2: float, f2: float) -> Tuple[float, float, float, float]:
        width = x2 - x1
        for k in range(1, self.BRACKET_EXPANSIONS + 1):
            new_lo = x1 - width * k
            new_hi = x2 + width * k
            f_lo = self.f(new_lo)
            f_hi = self.f(new_hi)
            if f1 * f_lo < 0:
                return new_lo, f_lo, x1, f1
            if f2 * f_hi < 0:
                return x2, f2, new_hi, f_hi
            if f_lo * f_hi < 0:
                return new_lo, f_lo, new_hi, f_hi
            x1, f1 = new_lo, f_lo
            x2, f2 = new_hi, f_hi
        # Fallback: dense linear scan inside the (now widened) interval.
        return self._scan_bracket(x1, f1, x2, f2)

    def _scan_bracket(self, x1: float, f1: float, x2: float, f2: float,
                      n_scan: int = 80) -> Tuple[float, float, float, float]:
        dx = (x2 - x1) / n_scan
        for i in range(1, n_scan + 1):
            x = x1 + i * dx
            fx = self.f(x)
            if f1 * fx < 0 or abs(fx) < self.precision_y:
                return x1, f1, x, fx
            x1, f1 = x, fx
        raise ValueError(
            f"No sign change in [{self.lower_bound}, {self.upper_bound}] "
            f"even after expansion. f({self.lower_bound})={f1:.4e}, "
            f"f({self.upper_bound})={f2:.4e}.")

    # =========================================================================
    # History
    # =========================================================================
    def _record(self, it: int, x1: float, x2: float,
                x_try: float, f_try: float, method_used: str) -> None:
        self.history.append({
            'iter': it,
            'x1': x1,
            'x2': x2,
            'x_try': x_try,
            'f_try': f_try,
            'x2_x1': x2 - x1,
            'method': method_used,
        })

    def _converged(self, f_try: float, x1: float, x2: float) -> bool:
        return (abs(f_try) < self.precision_y
                or abs(x2 - x1) < self.precision_x)

    # =========================================================================
    # Bisection
    # =========================================================================
    def _bisection(self, x1: float, f1: float,
                   x2: float, f2: float) -> float:
        for i in range(1, self.max_iter + 1):
            x_mid = 0.5 * (x1 + x2)
            f_mid = self.f(x_mid)
            self._record(i, x1, x2, x_mid, f_mid, "Bisection")
            if self._converged(f_mid, x1, x2):
                return x_mid
            if f_mid < 0:
                x1 = x_mid
            else:
                x2 = x_mid
        return 0.5 * (x1 + x2)

    # =========================================================================
    # Secant ("Newton" historical name in the PDF)
    # =========================================================================
    def _secant(self, x1: float, f1: float,
                x2: float, f2: float) -> float:
        for i in range(1, self.max_iter + 1):
            x_try = self._secant_step(x1, f1, x2, f2)
            f_try = self.f(x_try)
            self._record(i, x1, x2, x_try, f_try, "Newton")
            if self._converged(f_try, x1, x2):
                return x_try
            if f_try < 0:
                x1, f1 = x_try, f_try
            else:
                x2, f2 = x_try, f_try
        return self._secant_step(x1, f1, x2, f2)

    @staticmethod
    def _secant_step(x1: float, f1: float, x2: float, f2: float) -> float:
        if abs(f2 - f1) < 1e-15:
            return 0.5 * (x1 + x2)
        x_try = x1 - f1 * (x2 - x1) / (f2 - f1)
        return max(min(x_try, max(x1, x2)), min(x1, x2))

    # =========================================================================
    # Brent — parabolic + secant + bisection fallback
    # =========================================================================
    def _brent(self, x1: float, f1: float,
               x2: float, f2: float) -> float:
        x3 = self._secant_step(x1, f1, x2, f2)
        f3 = self.f(x3)
        self._record(1, x1, x2, x3, f3, "Newton")
        if self._converged(f3, x1, x2):
            return x3
        if f3 < 0:
            x1, f1 = x3, f3
        else:
            x2, f2 = x3, f3

        prev_f = abs(f3)
        for i in range(2, self.max_iter + 1):
            x_next, label = self._brent_next_guess(x1, f1, x2, f2, x3, f3)
            f_next = self.f(x_next)
            if i > 3 and abs(f_next) > 0.5 * prev_f:
                x_next = 0.5 * (x1 + x2)
                f_next = self.f(x_next)
                label = "Bisection"
            self._record(i, x1, x2, x_next, f_next, label)
            prev_f = abs(f_next)
            if self._converged(f_next, x1, x2):
                return x_next
            x3, f3 = x2, f2
            if f_next < 0:
                x1, f1 = x_next, f_next
            else:
                x2, f2 = x_next, f_next
        return 0.5 * (x1 + x2)

    def _brent_next_guess(self, x1: float, f1: float, x2: float, f2: float,
                          x3: float, f3: float) -> Tuple[float, str]:
        x_lo, x_hi = (x1, x2) if x1 < x2 else (x2, x1)
        x_par = self._inverse_quadratic_root(x1, f1, x2, f2, x3, f3)
        if x_par is not None and x_lo < x_par < x_hi:
            return x_par, "Brent"
        return self._secant_step(x1, f1, x2, f2), "Newton"

    @staticmethod
    def _inverse_quadratic_root(x1: float, f1: float,
                                x2: float, f2: float,
                                x3: float, f3: float) -> Optional[float]:
        d12, d23, d31 = x1 - x2, x2 - x3, x3 - x1
        denom = d12 * d23 * d31
        if abs(denom) < 1e-30:
            return None
        a = (x2 * (f3 - f1) + x3 * (f1 - f2) + x1 * (f2 - f3)) / denom
        if abs(a) < 1e-15:
            return None
        b = (f2 - f1) / (x2 - x1) - a * (x1 + x2)
        c = f1 - a * x1 * x1 - b * x1
        disc = b * b - 4.0 * a * c
        if disc < 0:
            return None
        sq = math.sqrt(disc)
        r1 = (-b + sq) / (2.0 * a)
        r2 = (-b - sq) / (2.0 * a)
        x_lo, x_hi = (x1, x2) if x1 < x2 else (x2, x1)
        in1 = x_lo <= r1 <= x_hi
        in2 = x_lo <= r2 <= x_hi
        if in1 and in2:
            return r1 if abs(r1 - x2) < abs(r2 - x2) else r2
        if in1:
            return r1
        if in2:
            return r2
        return None
