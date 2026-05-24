"""Cashflow / day-count basis tests."""

from __future__ import annotations

import datetime as dt
import unittest

from ois_bootstrap.cashflow import (
    DayCountBasis, InterestRateCashflow, RateType,
)


class TestBasis(unittest.TestCase):
    def test_act360_year_fraction(self):
        s = dt.datetime(2026, 1, 1)
        e = dt.datetime(2026, 7, 1)
        self.assertAlmostEqual(
            DayCountBasis.ACT360.year_fraction(s, e), 181 / 360.0, places=12)

    def test_act365_year_fraction(self):
        s = dt.datetime(2026, 1, 1)
        e = dt.datetime(2027, 1, 1)
        self.assertAlmostEqual(
            DayCountBasis.ACT365.year_fraction(s, e), 365 / 365.0, places=12)


class TestInterestRateCashflow(unittest.TestCase):
    def test_amount_act360(self):
        cf = InterestRateCashflow(
            notional=1_000_000, rate_type=RateType.FIXED,
            fixed_rate=0.02, basis=DayCountBasis.ACT360,
            start_date=dt.datetime(2026, 1, 7),
            end_date=dt.datetime(2027, 1, 7))
        self.assertAlmostEqual(cf.amount, 1_000_000 * 0.02 * 365 / 360, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
