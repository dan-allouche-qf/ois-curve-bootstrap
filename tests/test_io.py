"""IO round-trip tests."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import unittest

from ois_bootstrap import (
    CurveSolver, InterpolationMethod, SolvingMethod,
)
from ois_bootstrap.io import (
    load_curve, read_quotes_csv, save_curve,
    write_curve_csv, write_curve_json, write_quotes_csv,
)


AS_OF = dt.datetime(2026, 1, 5)
START = dt.datetime(2026, 1, 7)


def _bootstrap():
    cs = CurveSolver(AS_OF, START,
                     solving_method=SolvingMethod.BRENT,
                     interp_method=InterpolationMethod.LOG_LINEAR)
    cs.load_default_quotes()
    cs.bootstrap()
    return cs


class TestQuotesIO(unittest.TestCase):

    def test_round_trip(self):
        quotes = [("1M", 0.01), ("3M", 0.012), ("10Y", 0.024)]
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "q.csv")
            write_quotes_csv(p, quotes)
            back = read_quotes_csv(p)
        self.assertEqual(len(back), 3)
        for (t1, r1), (t2, r2) in zip(quotes, back):
            self.assertEqual(t1, t2)
            self.assertAlmostEqual(r1, r2, places=8)

    def test_percent_parsing(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "q.csv")
            with open(p, "w") as f:
                f.write("tenor,rate\n1M,1.000%\n10Y,2.4%\n")
            back = read_quotes_csv(p)
        self.assertAlmostEqual(back[0][1], 0.01, places=8)
        self.assertAlmostEqual(back[1][1], 0.024, places=8)


class TestCurveIO(unittest.TestCase):

    def test_csv_export_has_17_rows(self):
        cs = _bootstrap()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "curve.csv")
            write_curve_csv(p, cs)
            with open(p) as f:
                lines = f.readlines()
        self.assertEqual(len(lines), 18)  # header + 17

    def test_json_round_trip(self):
        cs = _bootstrap()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "curve.json")
            save_curve(p, cs)
            cs2 = load_curve(p)
        for r1, r2 in zip(cs.results, cs2.results):
            self.assertAlmostEqual(r1["zc_rate"], r2["zc_rate"], places=10)
            self.assertAlmostEqual(r1["df"], r2["df"], places=10)

    def test_json_payload_is_self_describing(self):
        cs = _bootstrap()
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "curve.json")
            write_curve_json(p, cs)
            with open(p) as f:
                d = json.load(f)
        # Spot check: every field needed to rebuild the curve is present.
        for key in ("as_of", "start_date", "solving_method", "interp_method",
                    "basis", "rate_type", "quotes", "results"):
            self.assertIn(key, d)
        self.assertEqual(len(d["quotes"]), 17)
        self.assertEqual(len(d["results"]), 17)


if __name__ == "__main__":
    unittest.main(verbosity=2)
