"""Command-line interface.

Examples:
    # Bootstrap with the built-in default quotes, print summary:
    python -m ois_bootstrap

    # Bootstrap from a quotes file, write the curve as JSON:
    python -m ois_bootstrap --quotes quotes.csv --output curve.json

    # Same, with verbose log and Brent + LogLinear:
    python -m ois_bootstrap --quotes quotes.csv \\
        --output curve.json --solver brent --interp loglinear -v

    # Diagnostics: residual repricing + arbitrage check
    python -m ois_bootstrap --quotes quotes.csv --diagnose

    # Launch the Tkinter GUI:
    python -m ois_bootstrap --gui
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from pathlib import Path
from typing import List, Tuple

from .cashflow import DayCountBasis, RateType
from .config import configure_logging
from .curve_solver import CurveSolver
from .interpolator import InterpolationMethod
from .io import read_quotes_csv, write_curve_csv, write_curve_json
from .root_solver import SolvingMethod


_SOLVERS = {m.name.lower(): m for m in SolvingMethod}
_INTERPS = {m.name.lower(): m for m in InterpolationMethod} | {
    "linear": InterpolationMethod.LINEAR,
    "loglinear": InterpolationMethod.LOG_LINEAR,
    "natural": InterpolationMethod.NATURAL_SPLINE,
    "flat": InterpolationMethod.FLAT_SPLINE,
}


# =============================================================================
# Argument parser
# =============================================================================
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ois_bootstrap",
        description="OIS curve bootstrapping toolkit.")
    p.add_argument("--quotes", type=Path,
                   help="CSV with two columns (tenor,rate). "
                        "Default: built-in 17-tenor quote set.")
    p.add_argument("--as-of", type=str, default="2026-01-05",
                   help="Curve as-of date (YYYY-MM-DD).")
    p.add_argument("--start", type=str, default="2026-01-07",
                   help="Swap start date (YYYY-MM-DD).")
    p.add_argument("--solver", choices=sorted(_SOLVERS), default="brent",
                   help="Root-solving method.")
    p.add_argument("--interp", choices=sorted(_INTERPS), default="loglinear",
                   help="Interpolation on ZC rates.")
    p.add_argument("--basis", choices=["ACT/360", "ACT/365"], default="ACT/360",
                   help="Day-count basis for forwards.")
    p.add_argument("--slow", action="store_true",
                   help="Use slow (daily-compound) OIS PV instead of the fast "
                        "DF shortcut.")
    p.add_argument("--round-estr", action="store_true",
                   help="Round forwards to ESTR convention (3rd decimal). "
                        "Implies --slow.")
    p.add_argument("--output", type=Path,
                   help="Write calibrated curve to CSV or JSON "
                        "(extension decides format).")
    p.add_argument("--diagnose", action="store_true",
                   help="Print residual repricing and arbitrage check.")
    p.add_argument("--gui", action="store_true",
                   help="Launch the Tkinter GUI instead of running a CLI bootstrap.")
    p.add_argument("-v", "--verbose", action="count", default=0,
                   help="Increase log verbosity (use -vv for DEBUG).")
    return p


# =============================================================================
# Run
# =============================================================================
def _load_quotes(path) -> List[Tuple[str, float]]:
    if path is None:
        return [(t, r) for t, r in CurveSolver.DEFAULT_QUOTES]
    return read_quotes_csv(path)


def _run_bootstrap(args) -> CurveSolver:
    quotes = _load_quotes(args.quotes)
    rate_type = (RateType.FLOAT_COMPOUNDED_OIS
                 if args.slow or args.round_estr
                 else RateType.FLOAT_COMPOUNDED_OIS_FAST)
    cs = CurveSolver(
        as_of=dt.datetime.strptime(args.as_of, "%Y-%m-%d"),
        start_date=dt.datetime.strptime(args.start, "%Y-%m-%d"),
        solving_method=_SOLVERS[args.solver.lower()],
        interp_method=_INTERPS[args.interp.lower()],
        basis=DayCountBasis.ACT360 if args.basis == "ACT/360"
               else DayCountBasis.ACT365,
        rate_type=rate_type,
        round_ois_forwards=args.round_estr,
        verbose=args.verbose >= 2,
    )
    cs.add_quotes(quotes)
    cs.bootstrap()
    return cs


def _print_summary(cs: CurveSolver) -> None:
    print(f"Bootstrap done in {cs.elapsed_seconds * 1000:.1f} ms — "
          f"{len(cs.results)} pillars, "
          f"{sum(r['iterations'] for r in cs.results)} solver iters.")
    print(f"{'Tenor':<6} {'ZC rate':>10} {'DF':>10} {'Forward':>10} {'Iter':>5}")
    for r in cs.results:
        print(f"{r['tenor']:<6} {r['zc_rate']:>10.4%} {r['df']:>10.6f} "
              f"{r['forward_rate']:>10.4%} {r['iterations']:>5d}")


def _run_diagnostics(cs: CurveSolver) -> int:
    residuals = cs.repricing_residuals()
    max_res = max(r for _, r in residuals)
    print()
    print("=== Residual repricing (|PV| / notional) ===")
    for tenor, r in residuals:
        flag = "✓" if r < cs.PrecisionY else "✗"
        print(f"  {flag} {tenor:>4}  {r:.2e}")
    print(f"  worst: {max_res:.2e}  (precision_y = {cs.PrecisionY:.0e})")

    print()
    print("=== Arbitrage check (DF monotonicity) ===")
    rep_pillars = cs.yc.arbitrage_check()
    rep_dense = cs.yc.arbitrage_check_dense()
    print(f"  pillars : {'✓ arbitrage-free' if rep_pillars else '✗ violations: '+str(len(rep_pillars.violations))}")
    print(f"  weekly  : {'✓ arbitrage-free' if rep_dense else '✗ violations: '+str(len(rep_dense.violations))}")
    return 0 if max_res < cs.PrecisionY and rep_pillars else 1


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    level = logging.WARNING
    if args.verbose == 1:
        level = logging.INFO
    elif args.verbose >= 2:
        level = logging.DEBUG
    configure_logging(level)

    if args.gui:
        from .gui import main as gui_main
        gui_main()
        return 0

    cs = _run_bootstrap(args)
    _print_summary(cs)

    if args.output:
        suffix = args.output.suffix.lower()
        if suffix == ".csv":
            write_curve_csv(args.output, cs)
        elif suffix == ".json":
            write_curve_json(args.output, cs)
        else:
            print(f"warning: unknown extension {suffix!r}, writing JSON",
                  file=sys.stderr)
            write_curve_json(args.output, cs)
        print(f"Wrote {args.output}.")

    if args.diagnose:
        return _run_diagnostics(cs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
