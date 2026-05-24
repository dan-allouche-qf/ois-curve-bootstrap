"""Negative-rate and inverted-curve tests.

The EUR market traded at negative rates from 2014 to 2022 — the bootstrapper
must not assume a positive zero floor. A multiplicative solver bracket like
`fixed_rate * 0.5` to `fixed_rate * 2.0` collapses to zero when the rate
touches zero, which is why the solver uses an additive bracket plus a
geometric expansion fallback.
"""

from __future__ import annotations

import datetime as dt
import unittest

from ois_bootstrap import (
    CurveSolver, InterpolationMethod, SolvingMethod,
)


AS_OF = dt.datetime(2026, 1, 5)
START = dt.datetime(2026, 1, 7)


def _bootstrap(quotes):
    cs = CurveSolver(AS_OF, START,
                     solving_method=SolvingMethod.BRENT,
                     interp_method=InterpolationMethod.LOG_LINEAR)
    cs.add_quotes(quotes)
    cs.bootstrap()
    return cs


class TestNegativeRates(unittest.TestCase):

    def test_all_negative_quotes(self):
        # Mid-2019 ESTR snapshot vibes: -50 bp short, slowly rising to -10 bp.
        quotes = [
            ("1M", -0.0050), ("3M", -0.0048), ("6M", -0.0046),
            ("1Y", -0.0040), ("2Y", -0.0035), ("5Y", -0.0020),
            ("10Y", -0.0010),
        ]
        cs = _bootstrap(quotes)
        self.assertEqual(len(cs.results), 7)
        # Every ZC rate should be negative.
        for r in cs.results:
            self.assertLess(r['zc_rate'], 0, msg=f"{r['tenor']} zc={r['zc_rate']}")
        # DFs must therefore be > 1 (discount factor for a negative rate is > 1).
        for r in cs.results:
            self.assertGreater(r['df'], 1.0, msg=f"{r['tenor']} df={r['df']}")
        # Repricing must still be precise.
        worst = max(res for _, res in cs.repricing_residuals())
        self.assertLess(worst, 1e-9)

    def test_zero_crossing(self):
        quotes = [
            ("1M", -0.0030), ("3M", -0.0020), ("6M", -0.0010),
            ("1Y", 0.0000), ("2Y", 0.0050), ("5Y", 0.0100),
        ]
        cs = _bootstrap(quotes)
        self.assertEqual(len(cs.results), 6)
        worst = max(res for _, res in cs.repricing_residuals())
        self.assertLess(worst, 1e-9)


class TestInvertedCurve(unittest.TestCase):

    def test_inverted_curve_calibrates(self):
        # Long end below short end (recession scare).
        quotes = [
            ("1M", 0.045), ("3M", 0.044), ("6M", 0.043),
            ("1Y", 0.040), ("2Y", 0.035), ("5Y", 0.030),
            ("10Y", 0.028), ("30Y", 0.025),
        ]
        cs = _bootstrap(quotes)
        self.assertEqual(len(cs.results), 8)
        worst = max(res for _, res in cs.repricing_residuals())
        self.assertLess(worst, 1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
