"""Compare two interpolations on the same quotes — Linear vs LogLinear."""

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ois_bootstrap import (
    CurveSolver, InterpolationMethod, SolvingMethod,
)
from ois_bootstrap.risk import curve_diff


def _bootstrap(im):
    cs = CurveSolver(
        as_of=dt.datetime(2026, 1, 5),
        start_date=dt.datetime(2026, 1, 7),
        solving_method=SolvingMethod.BRENT,
        interp_method=im,
    )
    cs.load_default_quotes()
    cs.bootstrap()
    return cs


def main():
    cs_lin = _bootstrap(InterpolationMethod.LINEAR)
    cs_log = _bootstrap(InterpolationMethod.LOG_LINEAR)

    diff = curve_diff(cs_lin, cs_log, step_days=30)
    s = diff.summary()
    print("Linear vs LogLinear on the same quotes:")
    for k, v in s.items():
        if "bp" in k:
            print(f"  {k:25s}: {v:>10.2f} bp")
        else:
            print(f"  {k:25s}: {v:>10.2e}")


if __name__ == "__main__":
    main()
