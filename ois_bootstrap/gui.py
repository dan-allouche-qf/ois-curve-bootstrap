"""Tkinter GUI: OIS curve bootstrapping.

Layout
    Header     ─ method / interpolation / fwd interval / ESTR / fast or slow
    Top row    ─ Swap config | ZC stats | Swap-quote table
    Middle row ─ Forward-rate schedule | Solver iteration log
    Bottom     ─ Two-pane chart (rates + DFs) and a status line

The window is resizable. The chart is drawn at the size of its frame, not
at a fixed inch count, so it fills the available space cleanly.
"""

from __future__ import annotations

import datetime as dt
import time
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox, ttk

import matplotlib.dates as mdates
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .cashflow import DayCountBasis, RateType
from .curve_solver import CurveSolver
from .interpolator import InterpolationMethod
from .io import (
    read_quotes_csv, write_curve_csv, write_curve_json,
)
from .root_solver import SolvingMethod
from .yield_curve import YieldCurve


# =============================================================================
# Constants
# =============================================================================
SOLVER_LABELS = {
    "Bisection": SolvingMethod.BISECTION,
    "Newton":    SolvingMethod.NEWTON,
    "Brent":     SolvingMethod.BRENT,
}
INTERP_LABELS = {
    "Linear":          InterpolationMethod.LINEAR,
    "LogLinear":       InterpolationMethod.LOG_LINEAR,
    "NaturalSpline":   InterpolationMethod.NATURAL_SPLINE,
    "FlatSpline":      InterpolationMethod.FLAT_SPLINE,
    "Kruger":          InterpolationMethod.KRUGER,
    "Bessel":          InterpolationMethod.BESSEL,
    "Akima1970":       InterpolationMethod.AKIMA_1970,
    "FritschButland": InterpolationMethod.FRITSCH_BUTLAND,
    "Steffen":         InterpolationMethod.STEFFEN,
}
FWD_INTERVAL_DAYS = {"1D": 1, "1W": 7, "2W": 14, "3W": 21, "1M": 30}
DEFAULT_QUOTES = [
    ("1M", "1.000%"), ("2M", "1.100%"), ("3M", "1.200%"),
    ("6M", "1.300%"), ("9M", "1.400%"), ("12M", "1.500%"),
    ("18M", "1.700%"), ("2Y", "1.800%"), ("3Y", "2.000%"),
    ("4Y", "2.100%"), ("5Y", "2.200%"), ("7Y", "2.300%"),
    ("10Y", "2.400%"), ("15Y", "2.500%"), ("20Y", "2.550%"),
    ("25Y", "2.500%"), ("30Y", "2.450%"),
]


# =============================================================================
# Parsing helpers
# =============================================================================
def parse_date(s: str) -> dt.datetime:
    s = s.strip()
    for fmt in ("%a %d-%b-%Y", "%d-%m-%Y", "%d-%b-%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: {s!r}")


def parse_rate(s) -> float:
    s = str(s).strip()
    has_pct = "%" in s
    s = s.replace("%", "")
    v = float(s)
    if has_pct or v >= 1:
        return v / 100.0
    return v


# =============================================================================
# GUI
# =============================================================================
class CurveBootstrapGUI:
    """Main application window."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("OIS Curve Bootstrapping")
        self.root.geometry("1500x1000")
        self.root.configure(bg="#f0f0f0")

        self.last_cs: CurveSolver | None = None

        self.main = ttk.Frame(root, padding="5")
        self.main.pack(fill=tk.BOTH, expand=True)

        self._build_header()
        self._build_top_row()
        self._build_middle_row()
        self._build_chart()
        self._build_status_bar()
        self._populate_default_quotes()

    # ----------------------------------------------------------------- header
    def _build_header(self) -> None:
        bar = ttk.Frame(self.main)
        bar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(bar, text="OIS Curve Bootstrap",
                  font=("Helvetica", 18, "bold")).pack(side=tk.LEFT)

        ctrl = ttk.Frame(bar)
        ctrl.pack(side=tk.RIGHT)

        ttk.Label(ctrl, text="Solver:").pack(side=tk.LEFT, padx=(0, 3))
        self.method_var = tk.StringVar(value="Brent")
        ttk.Combobox(ctrl, textvariable=self.method_var,
                     values=list(SOLVER_LABELS), width=10,
                     state="readonly").pack(side=tk.LEFT)

        ttk.Label(ctrl, text="Interp:").pack(side=tk.LEFT, padx=(12, 3))
        self.interp_var = tk.StringVar(value="LogLinear")
        ttk.Combobox(ctrl, textvariable=self.interp_var,
                     values=list(INTERP_LABELS), width=14,
                     state="readonly").pack(side=tk.LEFT)

        ttk.Label(ctrl, text="Fwd grid:").pack(side=tk.LEFT, padx=(12, 3))
        self.fwd_interval_var = tk.StringVar(value="3W")
        ttk.Combobox(ctrl, textvariable=self.fwd_interval_var,
                     values=list(FWD_INTERVAL_DAYS), width=5,
                     state="readonly").pack(side=tk.LEFT)

        self.round_ois_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl, text="Round forwards (ESTR)",
                        variable=self.round_ois_var).pack(side=tk.LEFT, padx=(12, 0))

        self.fast_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Fast PV (DF shortcut)",
                        variable=self.fast_var).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Button(ctrl, text="Bootstrap Curve", command=self.bootstrap,
                   width=18).pack(side=tk.LEFT, padx=(15, 0))

    # ---------------------------------------------------------------- top row
    def _build_top_row(self) -> None:
        top = ttk.Frame(self.main)
        top.pack(fill=tk.X, pady=5)
        self._build_swap_panel(top)
        self._build_yc_panel(top)
        self._build_quotes_panel(top)

    def _build_swap_panel(self, parent: ttk.Frame) -> None:
        f = ttk.LabelFrame(parent, text="Swap", padding="5")
        f.pack(side=tk.LEFT, padx=5, fill=tk.Y)
        fields = [
            ("Start date:", "start_date", "Wed 07-Jan-2026"),
            ("Currency:",   "currency",   "EUR"),
            ("Frequency:",  "frequency",  "1Y"),
            ("Basis:",      "basis",      "ACT/360"),
            ("Floating:",   "float_leg",  "FloatCmpOis"),
            ("Notional:",   "notional",   "1,000,000"),
        ]
        self.swap_vars = {}
        for i, (label, key, default) in enumerate(fields):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky="e", padx=5, pady=2)
            v = tk.StringVar(value=default)
            self.swap_vars[key] = v
            ttk.Entry(f, textvariable=v, width=18).grid(row=i, column=1, pady=2)
            if key in ("frequency", "basis"):
                ttk.Label(f, text="(fixed & floating)",
                          foreground="gray").grid(row=i, column=2, sticky="w", padx=3)

    def _build_yc_panel(self, parent: ttk.Frame) -> None:
        f = ttk.LabelFrame(parent, text="Zero-coupon curve", padding="5")
        f.pack(side=tk.LEFT, padx=5, fill=tk.Y)

        ttk.Label(f, text="As of date:").grid(row=0, column=0, sticky="e", padx=5, pady=2)
        self.as_of_var = tk.StringVar(value="Mon 05-Jan-2026")
        ttk.Entry(f, textvariable=self.as_of_var, width=18).grid(row=0, column=1, pady=2)

        ttk.Label(f, text="Interpolation:").grid(row=1, column=0, sticky="e", padx=5, pady=2)
        self.interp_display = ttk.Label(f, text="LogLinear",
                                        font=("Helvetica", 10, "bold"))
        self.interp_display.grid(row=1, column=1, sticky="w", padx=5)

        stats = [
            ("Method:",     "method_display", "Brent"),
            ("Total iter:", "iter_label",     "—"),
            ("Time (s):",   "time_label",     "—"),
            ("Min / Max:",  "minmax_label",   "—"),
        ]
        for i, (label, attr, default) in enumerate(stats, start=2):
            ttk.Label(f, text=label).grid(row=i, column=0, sticky="e", padx=5, pady=2)
            lbl = ttk.Label(
                f, text=default,
                font=("Helvetica", 10, "bold") if "iter" in attr else ("Helvetica", 10))
            lbl.grid(row=i, column=1, sticky="w", padx=5)
            setattr(self, attr, lbl)

        btns = ttk.Frame(f)
        btns.grid(row=len(stats) + 2, column=0, columnspan=2, pady=(8, 0), sticky="w")
        ttk.Button(btns, text="Load quotes…", command=self._load_quotes_dialog,
                   width=12).pack(side=tk.LEFT)
        ttk.Button(btns, text="Save curve…", command=self._save_curve_dialog,
                   width=12).pack(side=tk.LEFT, padx=(4, 0))

    def _build_quotes_panel(self, parent: ttk.Frame) -> None:
        f = ttk.LabelFrame(parent, text="Swap Quotes", padding="5")
        f.pack(side=tk.LEFT, padx=5, fill=tk.BOTH, expand=True)
        cols = ("Tenor", "Swap rate", "End date", "years", "ZC rate", "DF")
        self.zc_tree = ttk.Treeview(f, columns=cols, show="headings", height=8)
        for c in cols:
            self.zc_tree.heading(c, text=c)
            self.zc_tree.column(c, width=50 if c in ("Tenor", "years") else 85,
                                anchor="center")
        sb = ttk.Scrollbar(f, orient="vertical", command=self.zc_tree.yview)
        self.zc_tree.configure(yscrollcommand=sb.set)
        self.zc_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _populate_default_quotes(self) -> None:
        for tenor, rate in DEFAULT_QUOTES:
            self.zc_tree.insert("", "end", values=(tenor, rate, "", "", "", ""))

    # ------------------------------------------------------------- middle row
    def _build_middle_row(self) -> None:
        mid = ttk.Frame(self.main)
        mid.pack(fill=tk.BOTH, expand=True, pady=5)

        fwd = ttk.LabelFrame(mid, text="Forward rate", padding="5")
        fwd.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        cols = ("Start date", "Days", "Rate")
        self.fwd_tree = ttk.Treeview(fwd, columns=cols, show="headings", height=10)
        for c in cols:
            self.fwd_tree.heading(c, text=c)
            self.fwd_tree.column(c, width=120 if c == "Start date" else 55,
                                 anchor="center")
        sb1 = ttk.Scrollbar(fwd, orient="vertical", command=self.fwd_tree.yview)
        self.fwd_tree.configure(yscrollcommand=sb1.set)
        self.fwd_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb1.pack(side=tk.RIGHT, fill=tk.Y)

        slv = ttk.LabelFrame(mid, text="Solver log", padding="5")
        slv.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        cols = ("Tenor", "Try#", "x", "f(x)", "x1", "x2", "|x1-x2|")
        widths = [45, 35, 75, 95, 75, 75, 75]
        self.solver_tree = ttk.Treeview(slv, columns=cols, show="headings", height=10)
        for c, w in zip(cols, widths):
            self.solver_tree.heading(c, text=c)
            self.solver_tree.column(c, width=w, anchor="center")
        sb2 = ttk.Scrollbar(slv, orient="vertical", command=self.solver_tree.yview)
        self.solver_tree.configure(yscrollcommand=sb2.set)
        self.solver_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb2.pack(side=tk.RIGHT, fill=tk.Y)

    # ------------------------------------------------------------------ chart
    def _build_chart(self) -> None:
        f = ttk.LabelFrame(self.main, text="EUR yield curve", padding="5")
        f.pack(fill=tk.BOTH, expand=True, pady=5)
        self.fig = Figure(figsize=(14, 4.2), dpi=100)
        self.ax_rate = self.fig.add_subplot(121)
        self.ax_df = self.fig.add_subplot(122)
        for ax, title in ((self.ax_rate, "Rate Curves"),
                          (self.ax_df, "Discount Factors")):
            ax.set_title(title)
            ax.grid(True, linestyle="--", alpha=0.6)
        self.canvas = FigureCanvasTkAgg(self.fig, master=f)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------- status bar
    def _build_status_bar(self) -> None:
        self.status_var = tk.StringVar(value="Ready.")
        bar = ttk.Frame(self.main, padding="3")
        bar.pack(fill=tk.X)
        ttk.Label(bar, textvariable=self.status_var,
                  font=("Helvetica", 9), foreground="#444").pack(side=tk.LEFT)

    # ============================================================== bootstrap
    def bootstrap(self) -> None:
        try:
            as_of = parse_date(self.as_of_var.get())
            start = parse_date(self.swap_vars["start_date"].get())
            sm = SOLVER_LABELS.get(self.method_var.get(), SolvingMethod.BRENT)
            im = INTERP_LABELS.get(self.interp_var.get(),
                                    InterpolationMethod.LOG_LINEAR)
            rate_type = (RateType.FLOAT_COMPOUNDED_OIS_FAST
                         if self.fast_var.get()
                         else RateType.FLOAT_COMPOUNDED_OIS)
            cs = CurveSolver(
                as_of, start,
                solving_method=sm, interp_method=im,
                basis=DayCountBasis.ACT360,
                rate_type=rate_type,
                round_ois_forwards=self.round_ois_var.get(),
            )
            for item in self.zc_tree.get_children():
                tenor, rate_str = self.zc_tree.item(item)["values"][:2]
                cs.add_quote(str(tenor), parse_rate(rate_str))

            t0 = time.time()
            curve = cs.bootstrap()
            elapsed = time.time() - t0

            self._refresh_stats(cs, elapsed)
            self._refresh_zc_table(cs, start)
            self._refresh_fwd_table(cs, start, curve)
            self._refresh_solver_log(cs)
            self._refresh_chart(cs, start)
            self._refresh_status(cs, elapsed)
            self.last_cs = cs
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            traceback.print_exc()

    # ---------------------------------------------------------- UI refreshers
    def _refresh_stats(self, cs: CurveSolver, elapsed: float) -> None:
        iters = [r["iterations"] for r in cs.results]
        self.interp_display.config(text=self.interp_var.get())
        self.method_display.config(text=self.method_var.get())
        self.iter_label.config(text=f"{sum(iters)}")
        self.time_label.config(text=f"{elapsed:.4f}")
        self.minmax_label.config(text=f"{min(iters)} / {max(iters)}")

    def _refresh_zc_table(self, cs: CurveSolver, start: dt.datetime) -> None:
        for item in self.zc_tree.get_children():
            self.zc_tree.delete(item)
        for r in cs.results:
            years = (r["end_date"] - start).days / 365.0
            self.zc_tree.insert(
                "", "end",
                values=(r["tenor"],
                        f"{r['swap_rate']:.3%}",
                        r["end_date"].strftime("%a %d-%b-%Y"),
                        f"{years:.2f}",
                        f"{r['zc_rate']:.4%}",
                        f"{r['df']:.6f}"))

    def _refresh_fwd_table(self, cs: CurveSolver,
                           start: dt.datetime, curve: YieldCurve) -> None:
        for item in self.fwd_tree.get_children():
            self.fwd_tree.delete(item)
        step = FWD_INTERVAL_DAYS.get(self.fwd_interval_var.get(), 21)
        last = cs.results[-1]["end_date"]
        cur = start
        delta = dt.timedelta(days=step)
        while cur < last:
            nxt = min(cur + delta, last)
            r = curve.get_forward_rate(cur, nxt)
            self.fwd_tree.insert(
                "", "end",
                values=(cur.strftime("%a %d-%b-%Y"),
                        f"{(nxt - cur).days}",
                        f"{r:.4%}"))
            cur = nxt

    def _refresh_solver_log(self, cs: CurveSolver) -> None:
        for item in self.solver_tree.get_children():
            self.solver_tree.delete(item)
        for it in cs.all_iterations:
            self.solver_tree.insert(
                "", "end",
                values=(it.get("tenor", ""),
                        it["iter"],
                        f"{it['x_try']:.4%}",
                        f"{it['f_try']:.2f}",
                        f"{it['x1']:.4%}",
                        f"{it['x2']:.4%}",
                        f"{abs(it['x2_x1']):.4%}"))

    def _refresh_chart(self, cs: CurveSolver, start: dt.datetime) -> None:
        self.ax_rate.clear()
        self.ax_df.clear()
        if not cs.results:
            return
        dates = [r["end_date"] for r in cs.results]
        self._plot_rates(dates, cs)
        self._plot_dfs(dates, cs)
        self.fig.autofmt_xdate(rotation=45)
        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_rates(self, dates: list, cs: CurveSolver) -> None:
        swap = [r["swap_rate"] * 100 for r in cs.results]
        zc = [r["zc_rate"] * 100 for r in cs.results]
        fwd = [r["forward_rate"] * 100 for r in cs.results]
        self.ax_rate.plot(dates, swap, "-o", color="red",
                          label="Swap rate", linewidth=1.5, markersize=4)
        self.ax_rate.plot(dates, zc, "-s", color="blue",
                          label="Zero-coup. rate", linewidth=1.5, markersize=4)
        self.ax_rate.plot(dates, fwd, "-", color="gray",
                          label="Forward rate", linewidth=1)
        self.ax_rate.set_ylabel("Rate (%)")
        self.ax_rate.set_title(f"EUR Yield Curve ({self.interp_var.get()})")
        self.ax_rate.legend(loc="upper left", fontsize=8)
        self.ax_rate.grid(True, linestyle="--", alpha=0.6)
        self.ax_rate.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
        self.ax_rate.xaxis.set_major_locator(mdates.YearLocator(5))

    def _plot_dfs(self, dates: list, cs: CurveSolver) -> None:
        dfs = [r["df"] for r in cs.results]
        self.ax_df.plot(dates, dfs, "-o", color="darkorange",
                        linewidth=2, markersize=5)
        self.ax_df.set_ylabel("DF")
        self.ax_df.set_title("Discount Factors")
        self.ax_df.grid(True, linestyle="--", alpha=0.6)
        self.ax_df.xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
        self.ax_df.xaxis.set_major_locator(mdates.YearLocator(5))

    def _refresh_status(self, cs: CurveSolver, elapsed: float) -> None:
        bits = [
            f"{self.method_var.get()} / {self.interp_var.get()}",
            f"PV={'Fast' if self.fast_var.get() else 'Slow'}",
            f"ESTR rounding={'on' if self.round_ois_var.get() else 'off'}",
            f"{len(cs.results)} pts",
            f"{sum(r['iterations'] for r in cs.results)} iters",
            f"{elapsed * 1000:.0f} ms",
        ]
        self.status_var.set("  •  ".join(bits))

    # =========================================================== IO dialogs
    def _load_quotes_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="Load quotes CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            quotes = read_quotes_csv(path)
        except Exception as e:
            messagebox.showerror("Failed to read CSV", str(e))
            return
        for item in self.zc_tree.get_children():
            self.zc_tree.delete(item)
        for tenor, rate in quotes:
            self.zc_tree.insert("", "end",
                                values=(tenor, f"{rate:.4%}", "", "", "", ""))
        self.status_var.set(f"Loaded {len(quotes)} quotes from {path}.")

    def _save_curve_dialog(self) -> None:
        if self.last_cs is None:
            messagebox.showinfo("No curve", "Bootstrap a curve first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save curve",
            defaultextension=".json",
            filetypes=[("JSON", "*.json"), ("CSV", "*.csv")])
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                write_curve_csv(path, self.last_cs)
            else:
                write_curve_json(path, self.last_cs)
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            return
        self.status_var.set(f"Wrote {path}.")


# =============================================================================
# Entry point
# =============================================================================
def main():
    root = tk.Tk()
    CurveBootstrapGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
