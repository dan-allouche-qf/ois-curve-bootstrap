"""Shared fixtures for the test suite.

We keep the dependency on `unittest` (no pytest fixtures) so the suite runs
with `python -m unittest discover` exactly like in the original project,
while remaining runnable under pytest if the user prefers.
"""

import datetime as dt

AS_OF = dt.datetime(2026, 1, 5)
START = dt.datetime(2026, 1, 7)
TEST_POINTS = [(1.0, 0.02), (2.0, 0.025), (5.0, 0.03)]
