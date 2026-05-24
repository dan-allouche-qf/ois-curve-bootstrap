"""Bootstrap the default curve and print the calibrated pillars."""

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # examples → final/

from ois_bootstrap import (
    CurveSolver, InterpolationMethod, SolvingMethod,
)


def main():
    cs = CurveSolver(
        as_of=dt.datetime(2026, 1, 5),
        start_date=dt.datetime(2026, 1, 7),
        solving_method=SolvingMethod.BRENT,
        interp_method=InterpolationMethod.LOG_LINEAR,
    )
    cs.load_default_quotes()
    cs.bootstrap()

    print(f"{'Tenor':>6} {'ZC rate':>10} {'DF':>10} {'Forward':>10}")
    for r in cs.results:
        print(f"{r['tenor']:>6} {r['zc_rate']:>10.4%} {r['df']:>10.6f} "
              f"{r['forward_rate']:>10.4%}")

    worst_residual = max(res for _, res in cs.repricing_residuals())
    print(f"\nWorst repricing residual: {worst_residual:.2e}")
    print(f"Arbitrage-free: {cs.is_arbitrage_free(dense=True)}")


if __name__ == "__main__":
    main()
