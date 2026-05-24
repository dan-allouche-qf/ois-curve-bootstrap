# OIS Curve Bootstrapping

![CI](https://github.com/dan-allouche-qf/ois-curve-bootstrap/actions/workflows/ci.yml/badge.svg)

EUR OIS yield-curve bootstrapping toolkit.

Calibrates a zero-coupon curve from market par swap rates, supports nine
interpolation methods, three root-solving methods, ESTR forward rounding,
and ships with a Tkinter GUI, a CLI and a Python API.

## Highlights

- **Three solvers** — Bisection, Newton (secant), Brent (parabolic + adaptive).
- **Nine interpolations** — Linear, LogLinear, Natural & Flat splines, Kruger,
  Bessel, Akima 1970, Fritsch-Butland, Steffen.
- **Vectorized hot paths** — daily compounding and forward schedules run
  through numpy. The slow OIS path is **~30× faster** than a scalar Python
  loop on the same workload.
- **ESTR forward rounding** — wired all the way through the GUI.
- **Risk metrics** — DV01, key-rate durations, bump-and-revalue, curve diff.
- **IO** — quotes CSV import/export, calibrated curve CSV/JSON export, JSON
  curve persistence with `save_curve` / `load_curve`.
- **Adaptive solver bracket** — works on negative-rate quotes (typical EUR
  market 2014-2022).
- **59 unit tests** covering correctness, reproducibility, equivalence
  fast≡slow, residual repricing, arbitrage check, performance budgets.

## Install

```bash
pip install -r requirements.txt
# or for development:
pip install -e .
```

Python 3.10+ required. Dependencies: `numpy`, `python-dateutil`, `matplotlib`.

## Quick start

### Tkinter GUI

```bash
python main.py                  # legacy launcher
# or
python -m ois_bootstrap --gui   # modern entry point
```

### CLI

```bash
# Bootstrap with the built-in 17-tenor default quotes:
python -m ois_bootstrap

# Bootstrap from a CSV, write the curve as JSON:
python -m ois_bootstrap --quotes my_quotes.csv --output curve.json

# Run health checks (residual repricing + arbitrage):
python -m ois_bootstrap --diagnose

# ESTR forward rounding (slow path):
python -m ois_bootstrap --round-estr --output curve_rounded.json
```

### Python API

```python
import datetime as dt
from ois_bootstrap import (
    CurveSolver, InterpolationMethod, SolvingMethod,
)

cs = CurveSolver(
    as_of=dt.datetime(2026, 1, 5),
    start_date=dt.datetime(2026, 1, 7),
    solving_method=SolvingMethod.BRENT,
    interp_method=InterpolationMethod.LOG_LINEAR,
)
cs.load_default_quotes()
curve = cs.bootstrap()

for r in cs.results:
    print(f"{r['tenor']:>3}  ZC={r['zc_rate']:.4%}  DF={r['df']:.6f}")

# Health checks
print(cs.repricing_residuals())
print(cs.is_arbitrage_free(dense=True))
```

### Risk metrics

```python
from ois_bootstrap.risk import dv01, key_rate_durations, curve_diff
from ois_bootstrap.swap import Swap, tenor_to_date

end = tenor_to_date(cs.start_date, "10Y")
sw = Swap(cs.start_date, end, 1_000_000, 0.024, tenor="10Y")

print(f"Parallel DV01: €{dv01(cs, sw):.2f}")
for tenor, d in key_rate_durations(cs, sw):
    print(f"  KRD[{tenor}] = €{d:.2f}")
```

### IO

```python
from ois_bootstrap.io import (
    read_quotes_csv, save_curve, load_curve, write_curve_csv,
)

quotes = read_quotes_csv("eurusd_quotes.csv")     # [(tenor, rate), …]
save_curve("curve.json", cs)                      # JSON snapshot
cs2 = load_curve("curve.json")                    # rebuilds + re-bootstraps
write_curve_csv("curve.csv", cs)                  # for Excel
```

## Layout

```
.
├── pyproject.toml          # packaging
├── requirements.txt
├── README.md
├── .gitignore
├── main.py                 # backward-compatible GUI launcher
├── ois_bootstrap/
│   ├── __init__.py         # public API
│   ├── __main__.py         # `python -m ois_bootstrap`
│   ├── config.py           # constants: precision, max_iter, basis, …
│   ├── cashflow.py         # Cashflow, IRC, DayCountBasis, RateType
│   ├── interpolator.py     # 9 methods, scalar + vectorized eval
│   ├── root_solver.py      # Bisection / Newton / Brent + adaptive bracket
│   ├── yield_curve.py      # YieldCurve, ArbitrageReport, vec eval
│   ├── swap.py             # Swap + FixedLeg + FloatingLeg (fast / slow)
│   ├── curve_solver.py     # bootstrapping orchestration
│   ├── risk.py             # DV01, KRD, bump-and-revalue, curve diff
│   ├── io.py               # CSV / JSON import-export
│   ├── cli.py              # argparse entry point
│   └── gui.py              # Tkinter GUI
├── tests/                  # 59 unit tests, `python -m unittest discover tests`
└── examples/               # runnable scripts
```

## Math sketch

The curve stores **continuously compounded** ZC rates with a 365-day year:

$$ \mathrm{DF}(d) = \exp\!\Bigl(-r(d) \cdot (d - d_0) / 365\Bigr) $$

Forward rates use the swap's day-count basis (default ACT/360):

$$ f(d_1, d_2) = \Bigl(\mathrm{DF}_1/\mathrm{DF}_2 - 1\Bigr) \cdot \frac{N}{n_{12}} $$

Floating leg PV — fast path (DF telescoping shortcut):

$$ \mathrm{PV}_\text{fast} = N \cdot \bigl(\mathrm{DF}_s - \mathrm{DF}_e\bigr) $$

Floating leg PV — slow path with ESTR rounding:

$$ \mathrm{PV}_\text{slow} = N \cdot \Bigl(\prod_i (1 + \mathrm{round}(r_i, 5) \cdot n_i / N) - 1\Bigr) \cdot \mathrm{DF}_e $$

Without rounding, the daily product **telescopes** to $\mathrm{DF}_s/\mathrm{DF}_e$
and the slow path equals the fast path to machine precision (~1e-15 in practice).

## Performance

Benchmark: Brent + LOG_LINEAR, 17 default quotes, 2024 M-series MacBook Pro.
Runtimes are indicative — measured on M-series 2024, may vary ±30% on other hardware.

| Path | Naive Python | Vectorized (numpy) | Speedup |
|---|---|---|---|
| FAST PV bootstrap                          |  35.9 ms |  21.3 ms | 1.7× |
| SLOW PV bootstrap (no rounding)            | 743.4 ms |  21.9 ms |  34× |
| SLOW PV bootstrap (ESTR rounding)          |  5260 ms |   182 ms |  29× |
| Daily forward schedule, 30Y horizon        |  26.9 ms |  15.4 ms | 1.7× |

The 34× speedup on the SLOW path comes from an algebraic short-circuit:
when ESTR rounding is OFF the daily product collapses to `DF_s / DF_e`,
so the per-day work is skipped entirely. With rounding ON the gain comes
from numpy vectorization of the 11k-element daily compounding loop.

## Tests

```bash
python -m unittest discover tests
```

Coverage: 59 tests covering interpolator (every method, vec=scalar),
root solver (3 methods + adaptive bracket + negative rates), cashflow basis,
swap schedules, curve solver (17-pillar bootstrapping, fast≡slow, ESTR
rounding, residual repricing, reproducibility, validation), DV01 / KRD /
bump / diff, IO round-trips, and performance budgets.

## Known caveats

- **Spline residual repricing**. Bootstrapping with non-local interpolations
  (NaturalSpline, Kruger, Akima…) is single-pass: adding pillar `T_i`
  perturbs the spline coefficients on earlier intervals, so residual PVs
  at earlier maturities can reach O(1e-4). Multi-pass iterative bootstrap
  is left as future work.
- **ESTR rounding semantics**. Only the slow PV path respects rounding by
  construction; the fast path uses DFs directly. Setting
  `round_ois_forwards=True` on a fast-path solver is allowed but won't
  affect calibration. The CLI's `--round-estr` automatically forces the
  slow path.
