"""Centralized constants and tunables.

Edit a value here, not scattered across modules. Anything that was a "magic
number" before (precisions, max iter, day-count basis, default notional)
lives in one of two enums or one Settings dataclass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass


# =============================================================================
# Logging
# =============================================================================
LOGGER = logging.getLogger("ois_bootstrap")

DEFAULT_LOG_FORMAT = "%(levelname).1s %(asctime)s [%(name)s] %(message)s"


def configure_logging(level: int = logging.WARNING) -> None:
    """One-call helper used by the CLI and the GUI launcher."""
    if not LOGGER.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter(DEFAULT_LOG_FORMAT, "%H:%M:%S"))
        LOGGER.addHandler(h)
    LOGGER.setLevel(level)


# =============================================================================
# Numerical defaults
# =============================================================================
@dataclass(frozen=True)
class Settings:
    """Numerical defaults used by every solver and curve.

    These are intentionally conservative — you can override per call.
    """
    PRECISION_X: float = 1e-12       # absolute interval width to stop solver
    PRECISION_Y: float = 1e-8        # absolute |f(x)| target
    MAX_ITER: int = 40               # PDF requirement
    ANNUAL_BASIS: float = 365.0      # for r → DF: t = days / 365
    DEFAULT_NOTIONAL: float = 1_000_000.0
    BUMP_SIZE_BP: float = 1.0        # 1 basis point for DV01
    SOLVER_HALF_BRACKET: float = 0.05  # default symmetric half-width


SETTINGS = Settings()


# =============================================================================
# Curve quality thresholds
# =============================================================================
@dataclass(frozen=True)
class QualityThresholds:
    """Thresholds for `arbitrage_check` / `repricing_check` outcomes."""
    REPRICING_TOLERANCE: float = 1e-6      # |residual PV / notional|
    DF_DECREASING_TOLERANCE: float = 1e-12  # numerical slack for DF monotonicity


QUALITY = QualityThresholds()
