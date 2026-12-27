"""Cross-sectional sort backtest and performance stats.

Monthly rebalancing. Long top-quantile and short bottom-quantile of a factor.
Equal-weighted within each leg. Dollar-neutral. Optional transaction costs
and bootstrap confidence intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class BacktestResult:
    portfolio_returns: pd.Series     # monthly long-short return (gross)
    long_returns: pd.Series
    short_returns: pd.Series
    holdings: pd.DataFrame           # dates x tickers, weights
    turnover: float                  # avg fraction of gross book replaced per rebalance
    per_rebal_turnover: list[float] = field(default_factory=list)
    # sum(|w_t - w_{t-1}|) per rebalance: the actual notional traded, in units
    # of the $1-long/$1-short book that portfolio_returns is quoted against.
    per_rebal_traded_notional: list[float] = field(default_factory=list)
    # Equal-weight long-only return of every name eligible that month.
    benchmark_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    def net_returns(self, cost_bps_per_side: float) -> pd.Series:
        """Subtract transaction costs from the gross long-short return.

        cost_bps_per_side : one-way cost in bps, paid on every trade.

        Cost is charged on NOTIONAL TRADED, i.e. sum(|w_t - w_{t-1}|), which
        already counts both the sells and the buys. `turnover` is a reported
        ratio (notional / 2 / gross book), NOT a cost base: multiplying it by
        2 undercharges by a factor of `gross` (= 2 for a dollar-neutral L/S),
        which is exactly the bug this replaced. A full replacement of a
        $1-long/$1-short book trades ~4 units of notional and costs
        4 * cost_bps_per_side, not 2.
        """
        r = self.portfolio_returns.copy()
        # notional[0] is the trade at the SECOND rebalance; inception is free.
        cost = pd.Series(0.0, index=r.index)
        for i, nt in enumerate(self.per_rebal_traded_notional):
            if i + 1 < len(cost):
                cost.iloc[i + 1] = nt * cost_bps_per_side / 10_000
        return r - cost

    def stats(self, cost_bps_per_side: float = 0.0) -> dict:
        """Summary stats. Set cost_bps_per_side>0 to report net-of-cost."""
        r = self.portfolio_returns.dropna()
        net = self.net_returns(cost_bps_per_side).dropna() if cost_bps_per_side else r
        if len(net) < 2:
            return {}
        ann_ret = net.mean() * 12
        ann_vol = net.std() * np.sqrt(12)
        sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
        dd = max_drawdown(net)
        hit = (net > 0).mean()
        return {
            "ann_return": float(ann_ret),
            "ann_vol": float(ann_vol),
            "sharpe": float(sharpe),
            "max_drawdown": float(dd),
            "hit_rate": float(hit),
            "n_periods": int(len(net)),
            "turnover": float(self.turnover),
            "cost_bps_per_side": float(cost_bps_per_side),
        }

    def bootstrap_sharpe_ci(
        self,
        cost_bps_per_side: float = 0.0,
        n_boot: int = 2000,
        alpha: float = 0.05,
        seed: int = 0,
    ) -> tuple[float, float, float]:
        """(low, point, high) i.i.d.-bootstrap CI for the annualized Sharpe of
        the monthly L/S returns. Admissible only without serial dependence; see
        sharpe_ci(expected_block=...) otherwise."""
        ci = sharpe_ci(self.net_returns(cost_bps_per_side).values, 12.0,
                       n_boot, alpha, seed)
        return (ci["lo"], ci["point"], ci["hi"])

    def report(
        self,
        title: str = "backtest",
        cost_bps_per_side: float = 10.0,
        n_boot: int = 2000,
    ) -> str:
        """Pretty-printed report with gross and net stats plus bootstrap CI."""
        lines = [f"=== {title} ==="]
        gross = self.stats(cost_bps_per_side=0.0)
        net = self.stats(cost_bps_per_side=cost_bps_per_side)
        if not gross:
            return f"{title}: insufficient data"

        lines.append(f"{'metric':<20s} {'gross':>10s} {'net':>10s}")
        for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown", "hit_rate"):
            lines.append(f"{k:<20s} {gross[k]:>10.4f} {net[k]:>10.4f}")
        lines.append(f"{'n_periods':<20s} {gross['n_periods']:>10d}")
        lines.append(f"{'turnover/rebal':<20s} {gross['turnover']:>10.4f}")
        lines.append(f"{'cost_bps_per_side':<20s} {cost_bps_per_side:>10.1f}")

        if n_boot > 0:
            lo_g, pt_g, hi_g = self.bootstrap_sharpe_ci(0.0, n_boot=n_boot)
            lo_n, pt_n, hi_n = self.bootstrap_sharpe_ci(cost_bps_per_side, n_boot=n_boot)
            lines.append(f"{'sharpe_ci_gross':<20s} [{lo_g:.3f}, {hi_g:.3f}]  pt {pt_g:.3f}")
            lines.append(f"{'sharpe_ci_net':<20s} [{lo_n:.3f}, {hi_n:.3f}]  pt {pt_n:.3f}")
            # Monthly L/S returns are non-overlapping, so the i.i.d. CI above is
            # normally admissible -- but not always: hurst_ls_returns_sp100 has
            # Ljung-Box p = 0.004. Always print the dependence-robust CI too and
            # believe the WIDER one.
            blk = sharpe_ci(
                self.net_returns(cost_bps_per_side).dropna().values,
                periods_per_year=12.0, n_boot=n_boot, seed=0, expected_block=3.0)
            lines.append(f"{'sharpe_ci_net_block':<20s} "
                         f"[{blk['lo']:.3f}, {blk['hi']:.3f}]  pt {blk['point']:.3f}")
        b = self.benchmark_returns
        if len(b):
            lines.append(f"{'buy_and_hold_ew':<20s} sharpe {b.mean() / b.std() * np.sqrt(12):.3f}  "
                         f"ann_return {b.mean() * 12:.4f}  max_drawdown {max_drawdown(b):.4f}")
        return "\n".join(lines)


def cross_sectional_sort_backtest(
    factor: pd.DataFrame,          # dates x tickers
    prices: pd.DataFrame,          # dates x tickers, daily close
    n_quantiles: int = 5,
    rebal_freq: str = "ME",        # month-end
    min_names_per_leg: int = 5,
) -> BacktestResult:
    """Sort tickers by factor at each rebal date; long top / short bottom.

    The factor at month-end M determines holdings for month M+1. No lookahead.
    """
    common_cols = factor.columns.intersection(prices.columns)
    factor = factor[common_cols].copy()
    prices = prices[common_cols].copy()

    rets = np.log(prices).diff()
    monthly_rets = rets.resample(rebal_freq).sum()
    factor_m = factor.resample(rebal_freq).last()
    signal = factor_m.shift(1)

    long_rets, short_rets, ls_rets, bench_rets = [], [], [], []
    holdings_list = []
    prev_h = pd.Series(0.0, index=common_cols)
    turnover_list = []
    notional_list = []

    for date in signal.index:
        row = signal.loc[date].dropna()
        if len(row) < n_quantiles * min_names_per_leg:
            continue
        ranks = row.rank(pct=True)
        longs = ranks[ranks > (n_quantiles - 1) / n_quantiles].index
        shorts = ranks[ranks <= 1 / n_quantiles].index
        if len(longs) < min_names_per_leg or len(shorts) < min_names_per_leg:
            continue
        if date not in monthly_rets.index:
            continue

        period_ret = monthly_rets.loc[date]
        long_r = period_ret[longs].mean()
        short_r = period_ret[shorts].mean()
        long_rets.append((date, long_r))
        short_rets.append((date, short_r))
        ls_rets.append((date, long_r - short_r))
        bench_rets.append((date, period_ret[row.index].mean()))

        h = pd.Series(0.0, index=common_cols)
        h.loc[longs] = 1.0 / len(longs)
        h.loc[shorts] = -1.0 / len(shorts)
        holdings_list.append(h.rename(date))

        # notional traded = L1 weight change (counts both sells and buys);
        # turnover is that expressed as a fraction of the gross book.
        if prev_h.abs().sum() > 0:
            traded = float((h - prev_h).abs().sum())
            total_gross = h.abs().sum()
            notional_list.append(traded)
            turnover_list.append(
                float(traded / 2 / total_gross) if total_gross > 0 else np.nan)
        prev_h = h

    def _to_series(xs):
        if not xs:
            return pd.Series(dtype=float)
        idx, vals = zip(*xs)
        return pd.Series(vals, index=pd.DatetimeIndex(idx))

    holdings_df = pd.concat(holdings_list, axis=1).T if holdings_list else pd.DataFrame()
    return BacktestResult(
        portfolio_returns=_to_series(ls_rets),
        long_returns=_to_series(long_rets),
        short_returns=_to_series(short_rets),
        holdings=holdings_df,
        turnover=float(np.mean(turnover_list)) if turnover_list else np.nan,
        per_rebal_turnover=turnover_list,
        per_rebal_traded_notional=notional_list,
        benchmark_returns=_to_series(bench_rets),
    )


def walk_forward(variants: pd.DataFrame, train: int, test: int,
                 embargo: int = 0) -> tuple[pd.Series, list]:
    """Out-of-sample returns from choosing among strategy variants.

    variants is periods x variant returns. Each `test`-period block takes the
    variant with the best Sharpe over the `train` periods before it and nothing
    later. `embargo` drops the last k training periods, for signals whose
    lookback would otherwise span both windows. Returns the stitched
    out-of-sample series and the pick per block.
    """
    if variants.isna().any().any():
        raise ValueError("variant returns contain NaN")
    if len(variants) < train + test:
        raise ValueError(f"{len(variants)} periods is too short for train={train} test={test}")
    if not 0 <= embargo <= train - 2:
        raise ValueError(f"embargo={embargo} leaves fewer than 2 of {train} training periods")
    oos, picks = [], []
    for start in range(train, len(variants), test):
        fit = variants.iloc[start - train:start - embargo]
        picks.append((fit.mean() / fit.std()).idxmax())
        oos.append(variants[picks[-1]].iloc[start:start + test])
    return pd.concat(oos), picks


def rolling_factor(
    prices: pd.DataFrame,
    factor_fn,
    lookback_days: int,
    step_days: int = 21,
) -> pd.DataFrame:
    """Compute factor_fn(return_window) for each ticker on a rolling grid."""
    rets = np.log(prices).diff()
    dates = rets.index[lookback_days::step_days]
    out = pd.DataFrame(index=dates, columns=prices.columns, dtype=float)

    for date in dates:
        end_loc = rets.index.get_loc(date)
        start_loc = end_loc - lookback_days
        if start_loc < 0:
            continue
        window = rets.iloc[start_loc:end_loc]
        for ticker in prices.columns:
            series = window[ticker].dropna().values
            if len(series) < lookback_days * 0.8:
                out.loc[date, ticker] = np.nan
                continue
            try:
                out.loc[date, ticker] = factor_fn(series)
            except Exception:
                out.loc[date, ticker] = np.nan
    return out.astype(float)


# --- Bootstrap utilities -------------------------------------------------
#
# The i.i.d. bootstrap in BacktestResult.bootstrap_sharpe_ci assumes the
# return series has no serial dependence. That is defensible for the
# monthly, non-overlapping long-short series produced by
# cross_sectional_sort_backtest, but it is NOT safe in general -- notably
# for daily series or for any series built from OVERLAPPING forward-return
# windows, where the i.i.d. bootstrap understates CI width and makes a null
# look more precise than the data support. Use the stationary block
# bootstrap (Politis & Romano 1994) whenever dependence is possible; it
# resamples geometric-length blocks and so preserves short-range dependence.


def stationary_bootstrap_indices(
    n: int, expected_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis-Romano stationary bootstrap index sample of length n.

    Blocks have Geometric(1/expected_block) length and wrap circularly, so
    the resampled series is stationary and retains serial dependence up to
    roughly `expected_block` lags. expected_block=1 reduces to i.i.d.
    """
    if expected_block <= 1:
        return rng.integers(0, n, size=n)
    p = 1.0 / expected_block
    idx = np.empty(n, dtype=np.int64)
    cur = rng.integers(0, n)
    for i in range(n):
        idx[i] = cur
        if rng.random() < p:
            cur = rng.integers(0, n)
        else:
            cur = (cur + 1) % n
    return idx


def sharpe_ci(
    returns: np.ndarray,
    periods_per_year: float = 12.0,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
    expected_block: float = 1.0,
) -> dict:
    """Bootstrap CI for the annualized Sharpe of a return series.

    expected_block > 1 selects the stationary block bootstrap. Set it to
    roughly the number of periods over which returns stay dependent (for
    overlapping k-period returns sampled every period, use ~k).
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 12:
        return {"lo": np.nan, "point": np.nan, "hi": np.nan, "n": n}
    rng = np.random.default_rng(seed)
    ann = np.sqrt(periods_per_year)
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = r[stationary_bootstrap_indices(n, expected_block, rng)]
        sd = s.std()
        out[b] = s.mean() / sd * ann if sd > 0 else np.nan
    out = out[np.isfinite(out)]
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    point = r.mean() / r.std() * ann if r.std() > 0 else np.nan
    return {
        "lo": float(lo), "point": float(point), "hi": float(hi),
        "n": n, "expected_block": float(expected_block),
    }


def max_drawdown(returns) -> float:
    cum = np.cumprod(1 + np.asarray(returns, dtype=float))
    return float((cum / np.maximum.accumulate(cum) - 1).min())


def max_drawdown_ci(returns, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0,
                    expected_block: float = 3.0) -> dict:
    """Stationary-bootstrap CI for max drawdown. Drawdown depends on the order
    of returns, so the default resamples blocks rather than single periods."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 12 or not np.isfinite(r).all():
        raise ValueError("need at least 12 finite returns")
    rng = np.random.default_rng(seed)
    out = [max_drawdown(r[stationary_bootstrap_indices(len(r), expected_block, rng)])
           for _ in range(n_boot)]
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    return {"lo": float(lo), "point": max_drawdown(r), "hi": float(hi), "n": len(r)}


def paired_sharpe_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    periods_per_year: float = 12.0,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
    expected_block: float = 1.0,
) -> dict:
    """Bootstrap CI for Sharpe(a) - Sharpe(b) on PAIRED observations.

    a and b must be the same length and aligned in time (e.g. a gated
    strategy vs buy-and-hold over the same periods). Resampling the same
    index set for both preserves their contemporaneous correlation, which
    an unpaired bootstrap would destroy -- and since the two series here
    are highly correlated, the paired CI is much tighter and is the
    correct one for the "does the gate beat buy-and-hold" question.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"paired series must align: {len(a)} vs {len(b)}")
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 12:
        return {"lo": np.nan, "point": np.nan, "hi": np.nan, "n": n}
    rng = np.random.default_rng(seed)
    ann = np.sqrt(periods_per_year)

    def _sh(x):
        sd = x.std()
        return x.mean() / sd * ann if sd > 0 else np.nan

    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(n, expected_block, rng)
        out[i] = _sh(a[idx]) - _sh(b[idx])
    out = out[np.isfinite(out)]
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    return {
        "lo": float(lo), "point": float(_sh(a) - _sh(b)), "hi": float(hi),
        "p_gt_0": float((out > 0).mean()), "n": n,
        "expected_block": float(expected_block),
    }


def significance(returns, n_trials: int, trial_sharpe_std: float,
                 periods_per_year: float = 12.0) -> dict:
    """t-stat and deflated Sharpe ratio (Bailey & Lopez de Prado 2014).

    n_trials is how many strategy variants were tried in total and
    trial_sharpe_std the dispersion of their per-period Sharpes. `dsr` is the
    probability the true Sharpe exceeds the best one expected from n_trials
    zero-skill tries, allowing for skew and fat tails; `psr` is the same
    against zero, i.e. with no correction.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    se = np.sqrt((1 - stats.skew(r) * sr + (stats.kurtosis(r, fisher=False) - 1) / 4 * sr**2)
                 / (n - 1))
    gamma = 0.5772156649
    sr0 = trial_sharpe_std * ((1 - gamma) * stats.norm.ppf(1 - 1 / n_trials)
                              + gamma * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
    return {
        "n": n,
        "sharpe": float(sr * np.sqrt(periods_per_year)),
        "t_stat": float(sr * np.sqrt(n)),
        "psr": float(stats.norm.cdf(sr / se)),
        "expected_max_sharpe": float(sr0 * np.sqrt(periods_per_year)),
        "dsr": float(stats.norm.cdf((sr - sr0) / se)),
    }


TRIALS = Path(__file__).resolve().parents[2] / "results" / "trials.csv"


def record_trial(script: str, params: str, returns, path: Path = TRIALS) -> None:
    """Upsert one tried variant into the trial ledger, keyed on (script, params).

    A rerun replaces its own row, so the row count is the number of distinct
    variants tried. `sharpe` is per period, the unit `significance` deflates in.
    """
    r = np.asarray(returns, dtype=float)
    if len(r) < 24 or not np.isfinite(r).all() or r.std() == 0:
        raise ValueError(f"{script} [{params}]: {len(r)} returns, not a recordable trial")
    rows = (pd.read_csv(path, dtype=str) if path.exists()
            else pd.DataFrame(columns=["script", "params", "sharpe", "n"]))
    rows = rows[(rows["script"] != script) | (rows["params"] != params)].reset_index(drop=True)
    rows.loc[len(rows)] = [script, params, f"{r.mean() / r.std(ddof=1):.6f}", str(len(r))]
    tmp = path.with_suffix(".tmp")
    rows.to_csv(tmp, index=False)
    tmp.replace(path)


def trial_stats(path: Path = TRIALS) -> tuple[int, float]:
    """(trials tried, std of their per-period Sharpes) for `significance`.

    Rows with an empty Sharpe (never saved, or measured with a known lookahead)
    count as trials but cannot enter the dispersion.
    """
    rows = pd.read_csv(path)
    if rows.duplicated(["script", "params"]).any():
        raise ValueError(f"{path.name} has duplicate (script, params) rows")
    return len(rows), float(rows["sharpe"].std(ddof=1))
