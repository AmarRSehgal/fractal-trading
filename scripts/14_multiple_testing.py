"""t-stats and deflated Sharpe ratios for every committed L/S return series.

Answers the README caveat "multiple testing is not corrected for". Reads
results/*returns*.csv (monthly, GROSS of costs, so every number here is an
upper bound on the net one). The trial count and the dispersion of trial
Sharpes come from the ledger results/trials.csv, which also holds variants
that never wrote a series.

Usage:
    python3 scripts/14_multiple_testing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from fractal_trading.backtest import significance, trial_stats

RESULTS = Path(__file__).resolve().parents[1] / "results"

series = {}
for p in sorted(RESULTS.glob("*returns*.csv")):
    r = pd.read_csv(p, index_col=0)["return"].dropna()
    if len(r) < 24:
        sys.exit(f"{p.name}: only {len(r)} returns; refusing to compute statistics on it")
    # mom_baseline is the same series as fracdiff_compare_momentum_12_1, and a
    # duplicate is not a second trial.
    if not any(r.equals(seen) for seen in series.values()):
        series[p.stem.replace("_returns", "")] = r
n_trials, trial_std = trial_stats()
table = pd.DataFrame({name: significance(r, n_trials, trial_std)
                      for name, r in series.items()}).T
table.to_csv(RESULTS / "multiple_testing.csv", float_format="%.4f")
print(f"{len(series)} series, {n_trials} trials, monthly-Sharpe std across them {trial_std:.4f}")
print(table.to_string(float_format=lambda x: f"{x:.3f}"))
