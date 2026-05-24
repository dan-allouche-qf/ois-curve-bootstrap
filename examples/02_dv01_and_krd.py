"""Compute DV01 and key-rate durations of a 10Y swap under the default curve."""

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ois_bootstrap import (
    CurveSolver, DayCountBasis, InterpolationMethod, RateType,
    SolvingMethod, Swap, tenor_to_date,
)
from ois_bootstrap.risk import dv01, key_rate_durations


def main():
    cs = CurveSolver(
        as_of=dt.datetime(2026, 1, 5),
        start_date=dt.datetime(2026, 1, 7),
        solving_method=SolvingMethod.BRENT,
        interp_method=InterpolationMethod.LINEAR,
    )
    cs.load_default_quotes()
    cs.bootstrap()

    # 10Y receiver swap, 1mm notional, fixed 2.4%.
    end = tenor_to_date(cs.start_date, "10Y")
    sw = Swap(cs.start_date, end, 1_000_000, 0.024, tenor="10Y",
              basis=DayCountBasis.ACT360,
              rate_type=RateType.FLOAT_COMPOUNDED_OIS_FAST)

    pv_total = sw.pv(cs.yc)
    print(f"PV at par-ish 2.4% fixed: {pv_total:>12,.2f} EUR")
    print(f"Parallel 1bp DV01       : {dv01(cs, sw):>12,.2f} EUR\n")

    print("Key-rate durations (1bp bump per pillar):")
    krds = key_rate_durations(cs, sw, bump_bp=1.0)
    for tenor, d in krds:
        print(f"  {tenor:>4}  {d:>12,.2f} EUR")
    print(f"  {'sum':>4}  {sum(d for _, d in krds):>12,.2f} EUR")


if __name__ == "__main__":
    main()
