"""Swap schedule and PV tests."""

from __future__ import annotations

import datetime as dt
import unittest

from ois_bootstrap.swap import (
    Swap, tenor_to_date, tenor_to_years,
)

START = dt.datetime(2026, 1, 7)


class TestSchedules(unittest.TestCase):
    def test_short_tenor_single_cf(self):
        end = tenor_to_date(START, "6M")
        s = Swap(START, end, 1_000_000, 0.013, tenor="6M")
        self.assertEqual(len(s.pay_leg.schedule), 1)

    def test_long_tenor_annual_cfs(self):
        end = tenor_to_date(START, "5Y")
        s = Swap(START, end, 1_000_000, 0.022, tenor="5Y")
        self.assertEqual(len(s.pay_leg.schedule), 5)

    def test_30y_tenor(self):
        end = tenor_to_date(START, "30Y")
        s = Swap(START, end, 1_000_000, 0.0245, tenor="30Y")
        self.assertEqual(len(s.pay_leg.schedule), 30)


class TestTenorParsing(unittest.TestCase):
    def test_calendar_units(self):
        self.assertEqual(tenor_to_date(START, "1M"), dt.datetime(2026, 2, 7))
        self.assertEqual(tenor_to_date(START, "1Y"), dt.datetime(2027, 1, 7))
        self.assertEqual(tenor_to_date(START, "1W"), dt.datetime(2026, 1, 14))
        self.assertEqual(tenor_to_date(START, "30D"), dt.datetime(2026, 2, 6))

    def test_to_years(self):
        self.assertAlmostEqual(tenor_to_years("6M"), 0.5)
        self.assertAlmostEqual(tenor_to_years("1Y"), 1.0)
        self.assertAlmostEqual(tenor_to_years("30Y"), 30.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
