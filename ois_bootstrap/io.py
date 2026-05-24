"""CSV / JSON IO for quotes and calibrated curves.

Public surface:
    read_quotes_csv(path)      -> List[(tenor, rate)]
    write_quotes_csv(path, …)
    write_curve_csv(path, cs)
    write_curve_json(path, cs)
    save_curve(path, cs)       -- alias of write_curve_json
    load_curve(path)           -- returns a *bootstrapped* CurveSolver

The format is intentionally simple — readable by Excel and any text editor.
Quotes file: two columns `tenor,rate`. Rates may be in percent ("1.5%") or
fractional ("0.015"); the parser auto-detects, matching the GUI behaviour.
Curve file: tenor / end_date / swap_rate / zc_rate / df / forward_rate.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from pathlib import Path
from typing import List, Tuple, Union

from .cashflow import DayCountBasis, RateType
from .curve_solver import CurveSolver
from .interpolator import InterpolationMethod
from .root_solver import SolvingMethod


PathLike = Union[str, Path]


# =============================================================================
# Quotes
# =============================================================================
def _parse_rate(raw: str) -> float:
    s = str(raw).strip()
    has_pct = "%" in s
    s = s.replace("%", "").replace(",", "")
    v = float(s)
    if has_pct or v >= 1:
        return v / 100.0
    return v


def read_quotes_csv(path: PathLike) -> List[Tuple[str, float]]:
    """Read a 2-column CSV (tenor, rate). First non-empty line may be header."""
    out: List[Tuple[str, float]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for i, row in enumerate(reader):
            if not row or all(not c.strip() for c in row):
                continue
            tenor = row[0].strip()
            if i == 0 and not tenor[-1:].upper() in ("D", "W", "M", "Y"):
                continue  # header
            if len(row) < 2:
                raise ValueError(f"Row {i} missing rate column: {row!r}")
            out.append((tenor, _parse_rate(row[1])))
    return out


def write_quotes_csv(path: PathLike,
                     quotes: List[Tuple[str, float]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tenor", "rate"])
        for tenor, rate in quotes:
            w.writerow([tenor, f"{rate:.8f}"])


# =============================================================================
# Curve export
# =============================================================================
def write_curve_csv(path: PathLike, cs: CurveSolver) -> None:
    """Tenor / end_date / swap_rate / zc_rate / df / forward_rate."""
    if not cs.results:
        raise ValueError("CurveSolver has no results — call bootstrap() first.")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tenor", "end_date", "swap_rate",
                    "zc_rate", "df", "forward_rate", "iterations"])
        for r in cs.results:
            w.writerow([r["tenor"], r["end_date"].strftime("%Y-%m-%d"),
                        f"{r['swap_rate']:.10f}",
                        f"{r['zc_rate']:.10f}",
                        f"{r['df']:.10f}",
                        f"{r['forward_rate']:.10f}",
                        r["iterations"]])


def _serialize_curve(cs: CurveSolver) -> dict:
    return {
        "as_of": cs.as_of.strftime("%Y-%m-%d"),
        "start_date": cs.start_date.strftime("%Y-%m-%d"),
        "solving_method": cs.solving_method.value,
        "interp_method": cs.interp_method.value,
        "basis": cs.basis.value,
        "rate_type": cs.rate_type.value,
        "round_ois_forwards": cs.yc.round_ois_forwards,
        "notional": cs.notional,
        "quotes": [{"tenor": t, "rate": r} for t, _, r in cs.quotes],
        "results": [
            {
                "tenor": r["tenor"],
                "end_date": r["end_date"].strftime("%Y-%m-%d"),
                "swap_rate": r["swap_rate"],
                "zc_rate": r["zc_rate"],
                "forward_rate": r["forward_rate"],
                "df": r["df"],
                "iterations": r["iterations"],
            }
            for r in cs.results
        ],
    }


def write_curve_json(path: PathLike, cs: CurveSolver) -> None:
    with open(path, "w") as f:
        json.dump(_serialize_curve(cs), f, indent=2)


# =============================================================================
# Curve persistence
# =============================================================================
def save_curve(path: PathLike, cs: CurveSolver) -> None:
    """Alias of `write_curve_json`. Match `load_curve`."""
    write_curve_json(path, cs)


_METHOD_INV = {m.value: m for m in SolvingMethod}
_INTERP_INV = {m.value: m for m in InterpolationMethod}
_BASIS_INV = {b.value: b for b in DayCountBasis}
_RATE_TYPE_INV = {rt.value: rt for rt in RateType}


def load_curve(path: PathLike) -> CurveSolver:
    """Load a JSON curve produced by `save_curve` / `write_curve_json`.

    The returned solver is **already bootstrapped** — the saved quotes are
    re-run through the same configuration, so the result must match.
    """
    with open(path) as f:
        d = json.load(f)
    cs = CurveSolver(
        as_of=dt.datetime.strptime(d["as_of"], "%Y-%m-%d"),
        start_date=dt.datetime.strptime(d["start_date"], "%Y-%m-%d"),
        solving_method=_METHOD_INV[d["solving_method"]],
        interp_method=_INTERP_INV[d["interp_method"]],
        basis=_BASIS_INV[d["basis"]],
        rate_type=_RATE_TYPE_INV[d["rate_type"]],
        round_ois_forwards=d.get("round_ois_forwards", False),
        notional=d.get("notional", 1_000_000.0),
    )
    for q in d["quotes"]:
        cs.add_quote(q["tenor"], q["rate"])
    cs.bootstrap()
    return cs
