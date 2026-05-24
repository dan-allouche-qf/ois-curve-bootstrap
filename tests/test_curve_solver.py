"""Curve solver tests — bootstrapping correctness, fast vs slow, ESTR rounding,
reproducibility, residual repricing for every interpolation method."""

from __future__ import annotations

import datetime as dt
import unittest

from ois_bootstrap import (
    CurveSolver, InterpolationMethod, RateType, SolvingMethod,
)


AS_OF = dt.datetime(2026, 1, 5)
START = dt.datetime(2026, 1, 7)


def _bootstrap(sm: SolvingMethod, im: InterpolationMethod,
               *, round_ois: bool = False,
               rate_type: RateType = RateType.FLOAT_COMPOUNDED_OIS_FAST
               ) -> CurveSolver:
    cs = CurveSolver(AS_OF, START,
                     solving_method=sm, interp_method=im,
                     rate_type=rate_type, round_ois_forwards=round_ois)
    cs.load_default_quotes()
    cs.bootstrap()
    return cs


# =============================================================================
class TestCurveSolver(unittest.TestCase):

    def test_default_quotes_produce_17_results(self):
        for sm in SolvingMethod:
            for im in (InterpolationMethod.LINEAR, InterpolationMethod.LOG_LINEAR):
                cs = _bootstrap(sm, im)
                self.assertEqual(len(cs.results), 17,
                                 f"Failed for {sm.value}/{im.value}")

    def test_zc_rates_match_across_solvers(self):
        bi = _bootstrap(SolvingMethod.BISECTION, InterpolationMethod.LINEAR)
        ne = _bootstrap(SolvingMethod.NEWTON,    InterpolationMethod.LINEAR)
        br = _bootstrap(SolvingMethod.BRENT,     InterpolationMethod.LINEAR)
        for i in range(17):
            self.assertAlmostEqual(bi.results[i]['zc_rate'],
                                   ne.results[i]['zc_rate'], places=5)
            self.assertAlmostEqual(bi.results[i]['zc_rate'],
                                   br.results[i]['zc_rate'], places=5)

    def test_brent_iter_count_at_most_bisection(self):
        bi = _bootstrap(SolvingMethod.BISECTION, InterpolationMethod.LINEAR)
        br = _bootstrap(SolvingMethod.BRENT,     InterpolationMethod.LINEAR)
        self.assertLess(sum(r['iterations'] for r in br.results),
                        sum(r['iterations'] for r in bi.results))

    def test_df_strictly_decreasing(self):
        cs = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR)
        for i in range(len(cs.results) - 1):
            self.assertGreater(cs.results[i]['df'],
                               cs.results[i + 1]['df'])


class TestFastVsSlow(unittest.TestCase):
    """Across many tenors and interpolations, fast == slow when rounding is off."""

    def test_fast_and_slow_agree_for_linear(self):
        f = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR,
                       rate_type=RateType.FLOAT_COMPOUNDED_OIS_FAST)
        s = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR,
                       rate_type=RateType.FLOAT_COMPOUNDED_OIS)
        for fa, sa in zip(f.results, s.results):
            self.assertAlmostEqual(fa['zc_rate'], sa['zc_rate'], places=10,
                                   msg=f"divergence at {fa['tenor']}")

    def test_fast_and_slow_agree_for_loglinear(self):
        f = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LOG_LINEAR,
                       rate_type=RateType.FLOAT_COMPOUNDED_OIS_FAST)
        s = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LOG_LINEAR,
                       rate_type=RateType.FLOAT_COMPOUNDED_OIS)
        for fa, sa in zip(f.results, s.results):
            self.assertAlmostEqual(fa['zc_rate'], sa['zc_rate'], places=10,
                                   msg=f"divergence at {fa['tenor']}")


class TestEstrRounding(unittest.TestCase):

    def test_rounding_changes_zc_rates_in_slow_path(self):
        u = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR,
                       round_ois=False, rate_type=RateType.FLOAT_COMPOUNDED_OIS)
        r = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR,
                       round_ois=True, rate_type=RateType.FLOAT_COMPOUNDED_OIS)
        any_diff = any(abs(a['zc_rate'] - b['zc_rate']) > 1e-9
                       for a, b in zip(u.results, r.results))
        self.assertTrue(any_diff)


class TestRepricing(unittest.TestCase):
    """After bootstrap, every input quote re-prices to ~0.

    Subtle point about non-local interpolations: when calibrating maturity
    `T_i`, the curve is built up to that maturity only. A spline method
    re-fits the entire curve as new points are added, which shifts the DFs
    at *earlier* maturities. So the residual at T_i is exactly 0 only for
    LOCAL interpolations (LINEAR, LOG_LINEAR). For splines the residual is
    O(1e-4) — small but non-zero. A multi-pass bootstrap would reduce it to
    machine precision; left as future work.
    """

    LOCAL_METHODS = (
        InterpolationMethod.LINEAR,
        InterpolationMethod.LOG_LINEAR,
    )

    def test_repricing_machine_precision_for_local_methods(self):
        for im in self.LOCAL_METHODS:
            cs = _bootstrap(SolvingMethod.BRENT, im)
            worst = max(r for _, r in cs.repricing_residuals())
            self.assertLess(worst, 1e-9,
                            msg=f"{im.value}: worst residual {worst}")

    def test_repricing_loose_threshold_for_spline_methods(self):
        # Splines have global support — single-pass bootstrap leaves residuals.
        # We only assert "small" rather than "zero" until a multi-pass loop
        # is added.
        spline_methods = [m for m in InterpolationMethod
                          if m not in self.LOCAL_METHODS]
        for im in spline_methods:
            cs = _bootstrap(SolvingMethod.BRENT, im)
            worst = max(r for _, r in cs.repricing_residuals())
            self.assertLess(worst, 5e-3,
                            msg=f"{im.value}: worst residual {worst}")


class TestArbitrage(unittest.TestCase):
    """Linear and LogLinear must always be arbitrage-free."""

    def test_linear_arbitrage_free(self):
        cs = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR)
        self.assertTrue(cs.is_arbitrage_free(dense=True))

    def test_loglinear_arbitrage_free(self):
        cs = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LOG_LINEAR)
        self.assertTrue(cs.is_arbitrage_free(dense=True))


class TestReproducibility(unittest.TestCase):

    def test_two_runs_bit_exact(self):
        a = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR)
        b = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LINEAR)
        for ra, rb in zip(a.results, b.results):
            self.assertEqual(ra['zc_rate'], rb['zc_rate'])
            self.assertEqual(ra['df'],      rb['df'])

    def test_log_linear_snapshot(self):
        cs = _bootstrap(SolvingMethod.BRENT, InterpolationMethod.LOG_LINEAR)
        snap = {r['tenor']: r['zc_rate'] for r in cs.results}
        self.assertAlmostEqual(snap['1M'],  0.01013453, places=7)
        self.assertAlmostEqual(snap['10Y'], 0.02423055, places=7)
        self.assertAlmostEqual(snap['30Y'], 0.02442370, places=7)


class TestValidation(unittest.TestCase):

    def test_no_quotes_raises(self):
        cs = CurveSolver(AS_OF, START)
        with self.assertRaises(ValueError):
            cs.bootstrap()

    def test_duplicate_tenor_raises(self):
        cs = CurveSolver(AS_OF, START)
        cs.add_quote("1Y", 0.01)
        cs.add_quote("12M", 0.012)  # same end date as 1Y
        with self.assertRaises(ValueError):
            cs.bootstrap()


if __name__ == "__main__":
    unittest.main(verbosity=2)
