"""Root solver tests — bisection, secant, Brent, adaptive bracket."""

from __future__ import annotations

import math
import unittest

from ois_bootstrap.root_solver import RootSolver, SolvingMethod


CUBIC = lambda x: x ** 3 - x - 2  # root ≈ 1.5213797


class TestBasic(unittest.TestCase):
    def test_bisection(self):
        s = RootSolver(CUBIC, method=SolvingMethod.BISECTION,
                       lower_bound=1.0, upper_bound=2.0)
        self.assertAlmostEqual(s.solve(), 1.5213797, places=5)

    def test_newton(self):
        s = RootSolver(CUBIC, method=SolvingMethod.NEWTON,
                       lower_bound=1.0, upper_bound=2.0)
        self.assertAlmostEqual(s.solve(), 1.5213797, places=5)

    def test_brent(self):
        s = RootSolver(CUBIC, method=SolvingMethod.BRENT,
                       lower_bound=1.0, upper_bound=2.0)
        self.assertAlmostEqual(s.solve(), 1.5213797, places=5)

    def test_brent_at_least_as_fast_as_bisection(self):
        s_bi = RootSolver(CUBIC, method=SolvingMethod.BISECTION,
                          lower_bound=1.0, upper_bound=2.0)
        s_br = RootSolver(CUBIC, method=SolvingMethod.BRENT,
                          lower_bound=1.0, upper_bound=2.0)
        s_bi.solve(); s_br.solve()
        self.assertLessEqual(len(s_br.history), len(s_bi.history))

    def test_max_iterations_default_40(self):
        s = RootSolver(lambda x: x, method=SolvingMethod.BISECTION)
        self.assertEqual(s.max_iter, 40)

    def test_sin_root(self):
        s = RootSolver(math.sin, method=SolvingMethod.BRENT,
                       lower_bound=2.5, upper_bound=3.5)
        self.assertAlmostEqual(s.solve(), math.pi, places=6)


class TestAdaptiveBracket(unittest.TestCase):
    """When the user-supplied bracket misses the root, we expand."""

    def test_expand_when_root_outside_bracket(self):
        # Both endpoints positive; the expansion must find the negative side.
        s = RootSolver(CUBIC, method=SolvingMethod.BRENT,
                       lower_bound=1.6, upper_bound=2.0)
        # CUBIC(1.6) > 0 and CUBIC(2.0) > 0, so without expansion this would
        # raise; the adaptive bracket walks left until it sees a sign change.
        self.assertAlmostEqual(s.solve(), 1.5213797, places=5)

    def test_negative_root(self):
        f = lambda x: x + 0.005   # root at -0.005 (typical OIS quote)
        s = RootSolver(f, method=SolvingMethod.BRENT,
                       lower_bound=0.001, upper_bound=0.01)
        self.assertAlmostEqual(s.solve(), -0.005, places=8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
