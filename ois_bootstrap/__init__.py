"""Public API of the OIS curve bootstrapping toolkit.

Typical usage:
    >>> from ois_bootstrap import CurveSolver, SolvingMethod, InterpolationMethod
    >>> cs = CurveSolver(as_of, start, SolvingMethod.BRENT, InterpolationMethod.LOG_LINEAR)
    >>> cs.load_default_quotes()
    >>> cs.bootstrap()
    >>> cs.results               # list of dict pillars
    >>> cs.repricing_residuals() # health check

Risk metrics:
    >>> from ois_bootstrap.risk import dv01, key_rate_durations, parallel_bump

I/O:
    >>> from ois_bootstrap.io import read_quotes_csv, save_curve, load_curve
"""

from __future__ import annotations

__version__ = "1.0.0"

from .cashflow import (
    Cashflow,
    DayCountBasis,
    InterestRateCashflow,
    RateType,
)
from .config import LOGGER, QUALITY, SETTINGS, configure_logging
from .curve_solver import BootstrapRow, CurveSolver, PvParameters
from .interpolator import (
    DateXyPoint,
    DateYFunction,
    DateYPoint,
    InterpolationMethod,
    ResultChoice,
    XYFunction,
    XYPoint,
)
from .root_solver import RootSolver, SolvingMethod
from .swap import (
    Direction,
    FixedLeg,
    FloatingLeg,
    Leg,
    Swap,
    tenor_to_date,
    tenor_to_years,
)
from .yield_curve import (
    ArbitrageReport,
    Quote,
    YieldCurve,
    YieldCurveInput,
    ZeroCoupon,
)

__all__ = [
    "__version__",
    # cashflow
    "Cashflow", "DayCountBasis", "InterestRateCashflow", "RateType",
    # config
    "LOGGER", "QUALITY", "SETTINGS", "configure_logging",
    # curve_solver
    "BootstrapRow", "CurveSolver", "PvParameters",
    # interpolator
    "DateXyPoint", "DateYFunction", "DateYPoint",
    "InterpolationMethod", "ResultChoice", "XYFunction", "XYPoint",
    # root_solver
    "RootSolver", "SolvingMethod",
    # swap
    "Direction", "FixedLeg", "FloatingLeg", "Leg", "Swap",
    "tenor_to_date", "tenor_to_years",
    # yield_curve
    "ArbitrageReport", "Quote", "YieldCurve",
    "YieldCurveInput", "ZeroCoupon",
]
