"""Walk-forward Hurst sort on the committed S&P 100 factor, net of costs.

Six variants (long high-H or long low-H, 3/5/10 quantiles). Each test year
trades the variant with the best net Sharpe over the preceding training
window, so the stitched series is out-of-sample in the parameter choice too.
Cost per side is half-spread + fee + slippage; the table varies slippage.
Each cost is run twice: picking on the full training window, and with the
last --embargo months dropped (the 500-day factor lookback is ~24 months,
so an unembargoed pick and the test year share factor inputs).

Usage:
    python3 scripts/15_walkforward.py
"""
import argparse
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from fractal_trading.backtest import (cross_sectional_sort_backtest, max_drawdown_ci,
                                      record_trial, sharpe_ci, walk_forward)
from fractal_trading.data import load_prices

RESULTS = Path(__file__).resolve().parents[1] / "results"
SLIPPAGE_BPS = (0, 2, 7, 17, 37)

parser = argparse.ArgumentParser()
parser.add_argument("--end", default="2026-08-31")
parser.add_argument("--train", type=int, default=60)
parser.add_argument("--test", type=int, default=12)
parser.add_argument("--embargo", type=int, default=24)
parser.add_argument("--half_spread_bps", type=float, default=2.0)
parser.add_argument("--fee_bps", type=float, default=1.0)
parser.add_argument("--slippage_bps", type=float, default=7.0)
args = parser.parse_args()

factor = pd.read_csv(RESULTS / "hurst_factor_sp100_rolling.csv", index_col=0, parse_dates=True)
prices = load_prices(list(factor.columns), start="2005-01-01", end=args.end)
if prices.index[-1] < factor.index[-1]:
    sys.exit(f"prices end {prices.index[-1].date()}, before the factor's {factor.index[-1].date()}")

runs = {f"{'high' if sign > 0 else 'low'}H_q{q}":
        cross_sectional_sort_backtest(sign * factor, prices, n_quantiles=q)
        for sign in (1, -1) for q in (3, 5, 10)}

# The refetched prices must reproduce the committed script-03 series, or every
# number below is about different data.
committed = pd.read_csv(RESULTS / "hurst_ls_returns_sp100.csv", index_col=0,
                        parse_dates=True)["return"]
corr = runs["highH_q5"].portfolio_returns.corr(committed)
if not corr > 0.99:
    sys.exit(f"highH_q5 correlates {corr:.3f} with the committed series; refusing to report")

# highH_q5 is script 03's trial, already in the ledger.
for name, run in runs.items():
    if name != "highH_q5":
        record_trial("15", name, run.portfolio_returns)


def summarize(r: pd.Series) -> dict:
    sh, dd = sharpe_ci(r.values, expected_block=3.0), max_drawdown_ci(r.values)
    return {"n": len(r), "sharpe": sh["point"], "sharpe_lo": sh["lo"], "sharpe_hi": sh["hi"],
            "t_stat": r.mean() / r.std() * np.sqrt(len(r)),
            "max_dd": dd["point"], "max_dd_lo": dd["lo"], "max_dd_hi": dd["hi"]}


def write(df: pd.DataFrame, name: str):
    tmp = RESULTS / (name + ".tmp")
    df.to_csv(tmp, float_format="%.6f")
    tmp.replace(RESULTS / name)


rows = {}
for slippage, embargo in product(sorted({*SLIPPAGE_BPS, args.slippage_bps}), (0, args.embargo)):
    cost = args.half_spread_bps + args.fee_bps + slippage
    variants = pd.DataFrame({k: v.net_returns(cost) for k, v in runs.items()})
    oos, picks = walk_forward(variants, args.train, args.test, embargo)
    hindsight = (variants.loc[oos.index].mean() / variants.loc[oos.index].std()).max()
    rows[cost, embargo] = {**summarize(oos), "best_variant_in_hindsight": hindsight * np.sqrt(12)}
    if slippage == args.slippage_bps and embargo == 0:
        bench = runs["highH_q5"].benchmark_returns.loc[oos.index]
        pick = pd.Series(np.repeat(picks, args.test)[:len(oos)], index=oos.index)
        write(pd.DataFrame({"return": oos, "pick": pick, "buy_and_hold_ew": bench}),
              "walkforward_oos_sp100.csv")
        print(f"picks at {cost:.0f}bps/side: {pick.groupby(pick).size().to_dict()} (months)")

rows["buy_and_hold_ew", 0] = summarize(bench)
table = pd.DataFrame(rows).T.rename_axis(["cost_bps_per_side", "embargo_months"])
write(table, "walkforward_cost_sensitivity.csv")
print(f"out-of-sample {oos.index[0].date()}..{oos.index[-1].date()}, "
      f"train {args.train}m, test {args.test}m, {len(runs)} variants")
print(table.to_string(float_format=lambda x: f"{x:.3f}"))
