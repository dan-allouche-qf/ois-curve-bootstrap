"""Interpolator tests — every method, scalar and vectorized."""

from __future__ import annotations

import datetime as dt
import unittest

import numpy as np

from ois_bootstrap.interpolator import (
    DateYFunction,
    InterpolationMethod,
    ResultChoice,
    XYFunction,
)

TEST_POINTS = [(1.0, 0.02), (2.0, 0.025), (5.0, 0.03)]


def _make(method: InterpolationMethod) -> XYFunction:
    f = XYFunction(method=method)
    for x, y in TEST_POINTS:
        f.add_point(x, y)
    return f


class TestScalarEval(unittest.TestCase):

    def test_linear(self):
        f = _make(InterpolationMethod.LINEAR)
        self.assertAlmostEqual(f.get_y(1.5), 0.0225, places=6)

    def test_log_linear(self):
        f = _make(InterpolationMethod.LOG_LINEAR)
        self.assertAlmostEqual(f.get_y(1.0), 0.02, places=6)
        self.assertTrue(0.02 < f.get_y(1.5) < 0.025)

    def test_natural_spline_passes_through_knots(self):
        f = _make(InterpolationMethod.NATURAL_SPLINE)
        for x, y in TEST_POINTS:
            self.assertAlmostEqual(f.get_y(x), y, places=6)

    def test_kruger_no_overshoot(self):
        f = XYFunction(method=InterpolationMethod.KRUGER)
        for x, y in [(0, 30), (10, 130), (30, 150),
                     (50, 150), (70, 170)]:
            f.add_point(float(x), float(y))
        for x in range(30, 51):
            y = f.get_y(float(x))
            self.assertLessEqual(y, 150.001)
            self.assertGreaterEqual(y, 149.999)

    def test_all_methods_pass_through_knots(self):
        for method in InterpolationMethod:
            f = _make(method)
            for x, y in TEST_POINTS:
                self.assertAlmostEqual(f.get_y(x), y, places=9,
                                       msg=f"{method.value} at x={x}")

    def test_all_methods_flat_extrapolation(self):
        for method in InterpolationMethod:
            f = _make(method)
            self.assertAlmostEqual(f.get_y(0.5), 0.02, places=6)
            self.assertAlmostEqual(f.get_y(6.0), 0.03, places=6)

    def test_natural_spline_zero_second_derivative_at_ends(self):
        f = XYFunction(method=InterpolationMethod.NATURAL_SPLINE)
        for x, y in [(1, 0.02), (2, 0.025), (3, 0.028), (5, 0.03)]:
            f.add_point(x, y)
        d2 = f.get_y(1.001, ResultChoice.SECOND_DERIVATIVE)
        self.assertAlmostEqual(d2, 0.0, places=2)

    def test_continuity_at_knots(self):
        f = XYFunction(method=InterpolationMethod.NATURAL_SPLINE)
        for x, y in [(1, 0.02), (2, 0.025), (3, 0.028), (5, 0.03)]:
            f.add_point(x, y)
        for xi in (2.0, 3.0):
            self.assertAlmostEqual(f.get_y(xi - 1e-6), f.get_y(xi + 1e-6),
                                   places=4)


class TestVectorizedEval(unittest.TestCase):
    """Vectorized API must match the scalar API to machine precision."""

    def test_vec_matches_scalar_for_every_method(self):
        xs = np.linspace(0.5, 6.0, 200)
        for method in InterpolationMethod:
            f = _make(method)
            vec = f.get_y_vec(xs)
            scalar = np.array([f.get_y(float(x)) for x in xs])
            np.testing.assert_allclose(
                vec, scalar, atol=1e-12, rtol=0,
                err_msg=f"vec != scalar for {method.value}")


class TestDateYFunction(unittest.TestCase):

    def test_basic(self):
        ref = dt.datetime(2026, 1, 5)
        d = DateYFunction(ref, method=InterpolationMethod.LINEAR)
        d.add_point(dt.datetime(2027, 1, 5), 0.015)
        d.add_point(dt.datetime(2028, 1, 5), 0.02)
        y = d.get_y(dt.datetime(2027, 7, 5))
        self.assertTrue(0.015 < y < 0.02)

    def test_get_y_vec(self):
        ref = dt.datetime(2026, 1, 5)
        d = DateYFunction(ref, method=InterpolationMethod.LINEAR)
        d.add_point(dt.datetime(2027, 1, 5), 0.015)
        d.add_point(dt.datetime(2028, 1, 5), 0.02)
        ds = [dt.datetime(2027, 1, 5), dt.datetime(2027, 7, 5),
              dt.datetime(2028, 1, 5)]
        ys = d.get_y_vec(ds)
        self.assertAlmostEqual(ys[0], 0.015, places=10)
        self.assertAlmostEqual(ys[2], 0.02,  places=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
