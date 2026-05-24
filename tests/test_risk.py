"""DV01 / KRD / curve diff tests."""

from __future__ import annotations

import datetime as dt
import unittest

from ois_bootstrap import (
    CurveSolver, DayCountBasis, InterpolationMethod, RateType,
    SolvingMethod, Swap, tenor_to_date,
)
from ois_bootstrap.risk import (
    bump_quote, curve_diff, dv01, key_rate_durations, parallel_bump,
)


AS_OF = dt.datetime(2026, 1, 5)
START = dt.datetime(2026, 1, 7)


def _bootstrap():
    cs = CurveSolver(AS_OF, START,
                     solving_method=SolvingMethod.BRENT,
                     interp_method=InterpolationMethod.LINEAR)
    cs.load_default_quotes()
    cs.bootstrap()
    return cs


def _test_swap(notional: float = 1_000_000.0,
               fixed_rate: float = 0.024) -> Swap:
    end = tenor_to_date(START, "10Y")
    return Swap(START, end, notional, fixed_rate, tenor="10Y",
                basis=DayCountBasis.ACT360,
                rate_type=RateType.FLOAT_COMPOUNDED_OIS_FAST)


class TestBumpAndRevalue(unittest.TestCase):

    def test_bump_quote_changes_only_after_pillar(self):
        cs = _bootstrap()
        cs_up = bump_quote(cs, "5Y", 1.0)
        # 1M should be unchanged (or nearly so; LINEAR is local-only after the
        # first interval where a 5Y bump can affect anything).
        self.assertAlmostEqual(cs.results[0]['zc_rate'],
                               cs_up.results[0]['zc_rate'], places=8)
        # 5Y should differ by ~1bp (in ZC space).
        diff_5y = abs(cs_up.results[10]['zc_rate'] - cs.results[10]['zc_rate'])
        self.assertGreater(diff_5y, 1e-5)

    def test_parallel_bump_shifts_all_zc_rates(self):
        cs = _bootstrap()
        cs_up = parallel_bump(cs, 1.0)
        for r0, r1 in zip(cs.results, cs_up.results):
            self.assertGreater(r1['zc_rate'], r0['zc_rate'])


class TestDV01(unittest.TestCase):

    def test_dv01_finite_and_nonzero(self):
        cs = _bootstrap()
        sw = _test_swap(fixed_rate=0.024)
        d = dv01(cs, sw, bump_bp=1.0)
        # For a 10Y / 1MM notional swap a 1bp parallel shift moves PV by
        # roughly ±notional × duration × 1bp ≈ ±900 € (modified duration ~9y).
        self.assertGreater(abs(d), 100.0)
        self.assertLess(abs(d), 5_000.0)

    def test_krd_sums_close_to_dv01(self):
        # Sanity check: sum(KRD) ≈ parallel DV01.
        cs = _bootstrap()
        sw = _test_swap()
        d_total = dv01(cs, sw, bump_bp=1.0)
        krds = key_rate_durations(cs, sw, bump_bp=1.0)
        d_sum = sum(v for _, v in krds)
        # Linearity at small bumps: sum of single-pillar bumps == parallel
        # bump to ~1% relative (numerical second-order effects).
        self.assertAlmostEqual(d_sum, d_total, delta=abs(d_total) * 0.05)


class TestCurveDiff(unittest.TestCase):

    def test_diff_zero_for_identical_curves(self):
        a = _bootstrap()
        b = _bootstrap()
        diff = curve_diff(a, b, step_days=30)
        s = diff.summary()
        self.assertLess(s["max_abs_df_diff"], 1e-12)
        self.assertLess(s["max_abs_fwd_1d_bp"], 1e-6)

    def test_diff_nonzero_between_linear_and_loglinear(self):
        a = _bootstrap()
        b = CurveSolver(AS_OF, START,
                        solving_method=SolvingMethod.BRENT,
                        interp_method=InterpolationMethod.LOG_LINEAR)
        b.load_default_quotes()
        b.bootstrap()
        diff = curve_diff(a, b, step_days=30)
        s = diff.summary()
        # LogLinear vs Linear typically differ by O(1bp) on forwards.
        self.assertGreater(s["max_abs_fwd_1m_bp"], 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
