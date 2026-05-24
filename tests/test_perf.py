"""Soft performance regression tests.

Each test asserts a generous upper bound — picked roughly 5x the observed
time on a 2024 M-series MacBook Pro — so they don't flap on slower CI nodes
but DO catch a Python-loop regression in the slow OIS path.
"""

from __future__ import annotations

import datetime as dt
import time
import unittest

from ois_bootstrap import (
    CurveSolver, InterpolationMethod, RateType, SolvingMethod, Swap,
    tenor_to_date, DayCountBasis,
)


AS_OF = dt.datetime(2026, 1, 5)
START = dt.datetime(2026, 1, 7)


class TestBootstrapBudgets(unittest.TestCase):

    def test_fast_bootstrap_under_300ms(self):
        cs = CurveSolver(AS_OF, START,
                         solving_method=SolvingMethod.BRENT,
                         interp_method=InterpolationMethod.LINEAR)
        cs.load_default_quotes()
        t = time.perf_counter()
        cs.bootstrap()
        self.assertLess(time.perf_counter() - t, 0.30)

    def test_slow_bootstrap_under_2s(self):
        # The slow path now lives entirely in numpy — it must clear the
        # vectorization budget, not the Python-loop budget (~5 s before).
        cs = CurveSolver(AS_OF, START,
                         solving_method=SolvingMethod.BRENT,
                         interp_method=InterpolationMethod.LINEAR,
                         rate_type=RateType.FLOAT_COMPOUNDED_OIS)
        cs.load_default_quotes()
        t = time.perf_counter()
        cs.bootstrap()
        self.assertLess(time.perf_counter() - t, 2.0)


class TestSinglePV(unittest.TestCase):

    def test_30y_slow_pv_under_50ms(self):
        cs = CurveSolver(AS_OF, START,
                         solving_method=SolvingMethod.BRENT,
                         interp_method=InterpolationMethod.LINEAR)
        cs.load_default_quotes()
        cs.bootstrap()
        end = tenor_to_date(START, "30Y")
        sw = Swap(START, end, 1_000_000, 0.024, tenor="30Y",
                  basis=DayCountBasis.ACT360,
                  rate_type=RateType.FLOAT_COMPOUNDED_OIS)
        t = time.perf_counter()
        sw.pv(cs.yc)
        self.assertLess(time.perf_counter() - t, 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
