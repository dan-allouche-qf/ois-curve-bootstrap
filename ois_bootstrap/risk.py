"""Curve risk metrics: DV01, key rate durations, bump-and-revalue, curve diff.

All bumps are applied to **input par rates** (not directly to ZC rates), so
the relationship between the bump and the resulting ZC term-structure
respects the bootstrapping logic.

Examples:
    >>> from ois_bootstrap.risk import dv01, key_rate_durations, curve_diff
    >>> dv01_per_pillar = key_rate_durations(curve_solver, target_swap)
    >>> total = dv01(curve_solver, target_swap)            # parallel 1bp shift
    >>> diff_summary = curve_diff(cs_linear, cs_loglinear) # forwards 1D/1M/1Y
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import SETTINGS
from .curve_solver import CurveSolver
from .swap import Swap


# =============================================================================
# Public results
# =============================================================================
@dataclass
class CurveDiff:
    """Output of `curve_diff`."""
    grid: List[dt.datetime]
    df_diff: np.ndarray         # df_a - df_b at each grid point
    fwd_1d_diff: np.ndarray     # 1-day forward difference
    fwd_1m_diff: np.ndarray     # 30-day forward difference
    fwd_1y_diff: np.ndarray     # 365-day forward difference

    def summary(self) -> Dict[str, float]:
        return {
            "max_abs_df_diff": float(np.nanmax(np.abs(self.df_diff))),
            "max_abs_fwd_1d_bp": float(np.nanmax(np.abs(self.fwd_1d_diff))) * 1e4,
            "max_abs_fwd_1m_bp": float(np.nanmax(np.abs(self.fwd_1m_diff))) * 1e4,
            "max_abs_fwd_1y_bp": float(np.nanmax(np.abs(self.fwd_1y_diff))) * 1e4,
        }


# =============================================================================
# Helpers
# =============================================================================
def _clone_solver(cs: CurveSolver) -> CurveSolver:
    """Return a fresh CurveSolver with the same config and quotes."""
    new = CurveSolver(
        as_of=cs.as_of, start_date=cs.start_date,
        solving_method=cs.solving_method,
        interp_method=cs.interp_method,
        basis=cs.basis,
        rate_type=cs.rate_type,
        round_ois_forwards=cs.yc.round_ois_forwards,
        verbose=False,
        notional=cs.notional,
    )
    return new


def _bumped_solver(cs: CurveSolver,
                   per_quote_bump_bp: List[float]) -> CurveSolver:
    """Build a new solver where each quote is bumped by the matching value (bp)."""
    if len(per_quote_bump_bp) != len(cs.quotes):
        raise ValueError(
            f"Need {len(cs.quotes)} bumps, got {len(per_quote_bump_bp)}.")
    new = _clone_solver(cs)
    for (tenor, _, rate), bp in zip(cs.quotes, per_quote_bump_bp):
        new.add_quote(tenor, rate + bp * 1e-4)
    new.bootstrap()
    return new


# =============================================================================
# Bump-and-revalue
# =============================================================================
def bump_quote(cs: CurveSolver, tenor: str, bump_bp: float) -> CurveSolver:
    """Bump a single tenor by `bump_bp` basis points and re-bootstrap.

    Args:
        cs: an already-bootstrapped solver.
        tenor: which tenor to shift (must match an input quote).
        bump_bp: shift size in basis points (1.0 = +1 bp).

    Returns:
        A new bootstrapped solver with the bumped curve.
    """
    bumps = [bump_bp if t == tenor else 0.0 for t, _, _ in cs.quotes]
    return _bumped_solver(cs, bumps)


def parallel_bump(cs: CurveSolver,
                  bump_bp: float = SETTINGS.BUMP_SIZE_BP) -> CurveSolver:
    """Shift every quote by the same amount and re-bootstrap."""
    return _bumped_solver(cs, [bump_bp] * len(cs.quotes))


# =============================================================================
# DV01 / KRD
# =============================================================================
def _swap_pv_under(cs: CurveSolver, instrument: Swap) -> float:
    return instrument.pv(cs.yc)


def dv01(cs: CurveSolver, instrument: Swap,
         bump_bp: float = SETTINGS.BUMP_SIZE_BP) -> float:
    """Parallel 1bp DV01 of `instrument` under curve `cs`.

    DV01 = PV(curve_bumped + 1bp) - PV(curve_base)
    Returns a currency amount (sign convention: long fixed receiver positive).
    """
    pv0 = _swap_pv_under(cs, instrument)
    cs_up = parallel_bump(cs, bump_bp)
    pv1 = instrument.pv(cs_up.yc)
    return pv1 - pv0


def key_rate_durations(
        cs: CurveSolver,
        instrument: Swap,
        bump_bp: float = SETTINGS.BUMP_SIZE_BP,
) -> List[Tuple[str, float]]:
    """Per-pillar DV01: bump each quote individually and record ΔPV.

    Returns:
        List of (tenor, delta_pv). Their sum is the DV01 for an *individual*
        bump rather than a single parallel shift, but for OIS curves the two
        agree to ~3 significant digits.
    """
    pv0 = _swap_pv_under(cs, instrument)
    out: List[Tuple[str, float]] = []
    for i, (tenor, _, _) in enumerate(cs.quotes):
        bumps = [0.0] * len(cs.quotes)
        bumps[i] = bump_bp
        cs_up = _bumped_solver(cs, bumps)
        out.append((tenor, instrument.pv(cs_up.yc) - pv0))
    return out


# =============================================================================
# Curve diff
# =============================================================================
def curve_diff(cs_a: CurveSolver,
               cs_b: CurveSolver,
               step_days: int = 30,
               horizon_days: Optional[int] = None) -> CurveDiff:
    """Difference between two calibrated curves on a regular date grid.

    Args:
        cs_a, cs_b: both must already be bootstrapped.
        step_days: spacing of the grid (default monthly).
        horizon_days: end of the grid relative to cs_a.start_date. Defaults
            to the last calibrated maturity.

    Returns:
        A CurveDiff with element-wise differences and a `summary()` helper.
    """
    if not cs_a.results or not cs_b.results:
        raise ValueError("Both solvers must be bootstrapped first.")

    start = cs_a.start_date
    end = cs_a.results[-1]["end_date"]
    if horizon_days is None:
        horizon_days = (end - start).days
    n = horizon_days // step_days + 1
    grid_offsets = (np.arange(n) * step_days).astype(int)
    grid = [start + dt.timedelta(days=int(off)) for off in grid_offsets]

    as_of_offsets_a = grid_offsets + (start - cs_a.yc.as_of).days
    as_of_offsets_b = grid_offsets + (start - cs_b.yc.as_of).days
    dfs_a = cs_a.yc.get_dfs_by_offset(as_of_offsets_a)
    dfs_b = cs_b.yc.get_dfs_by_offset(as_of_offsets_b)
    df_diff = dfs_a - dfs_b

    def _fwd(yc, off, n_days):
        denom = yc.basis.denominator
        offsets_l = off
        offsets_r = off + n_days
        df_l = yc.get_dfs_by_offset(offsets_l)
        df_r = yc.get_dfs_by_offset(offsets_r)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (df_l / df_r - 1.0) * (denom / n_days)

    return CurveDiff(
        grid=grid,
        df_diff=df_diff,
        fwd_1d_diff=_fwd(cs_a.yc, as_of_offsets_a, 1)
                    - _fwd(cs_b.yc, as_of_offsets_b, 1),
        fwd_1m_diff=_fwd(cs_a.yc, as_of_offsets_a, 30)
                    - _fwd(cs_b.yc, as_of_offsets_b, 30),
        fwd_1y_diff=_fwd(cs_a.yc, as_of_offsets_a, 365)
                    - _fwd(cs_b.yc, as_of_offsets_b, 365),
    )
