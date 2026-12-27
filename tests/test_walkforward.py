"""Walk-forward selection, drawdown CI, benchmark and one-bar look-ahead guards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from fractal_trading.backtest import (cross_sectional_sort_backtest, max_drawdown,
                                      max_drawdown_ci, walk_forward)


def _panel(n_days=1500, n_tickers=20, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_days)
    rets = pd.DataFrame(rng.standard_normal((n_days, n_tickers)) * 0.01,
                        index=dates, columns=[f"T{i}" for i in range(n_tickers)])
    return 100 * np.exp(rets.cumsum())


def _variants():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((36, 2)) * 0.01
    # a wins the first 12 periods, b the next 12
    drift = np.r_[np.tile([0.02, -0.02], (12, 1)), np.tile([-0.02, 0.02], (24, 1))]
    return pd.DataFrame(noise + drift, columns=["a", "b"])


def test_walk_forward_trades_the_in_sample_winner_out_of_sample():
    v = _variants()
    oos, picks = walk_forward(v, train=12, test=12)
    assert picks == ["a", "b"]
    assert oos.index.tolist() == list(range(12, 36))
    assert oos.iloc[:12].equals(v["a"].iloc[12:24])     # the loser of its own block
    assert oos.iloc[:12].mean() < 0 < v["b"].iloc[12:24].mean()


def test_walk_forward_pick_ignores_the_block_it_trades():
    v = _variants()
    tampered = v.copy()
    tampered.iloc[24:] = tampered.iloc[24:] * -50
    assert walk_forward(tampered, 12, 12)[1] == walk_forward(v, 12, 12)[1]
    assert walk_forward(tampered, 12, 12)[0].iloc[:12].equals(walk_forward(v, 12, 12)[0].iloc[:12])


def test_embargo_excludes_the_last_k_training_periods():
    v = _variants()
    tampered = v.copy()
    for start in (12, 24):          # the 6 periods before each test block
        tampered.iloc[start - 6:start] = tampered.iloc[start - 6:start] * -50
    assert walk_forward(tampered, 12, 12, embargo=6)[1] == walk_forward(v, 12, 12)[1] == ["a", "b"]
    assert walk_forward(tampered, 12, 12)[1] == ["b", "a"]
    assert walk_forward(v, 12, 12, embargo=0)[0].equals(walk_forward(v, 12, 12)[0])
    for bad in (-1, 11):
        with pytest.raises(ValueError, match="embargo"):
            walk_forward(v, 12, 12, embargo=bad)


def test_walk_forward_fails_closed_on_nan_or_short_input():
    v = _variants()
    with pytest.raises(ValueError, match="NaN"):
        walk_forward(v.where(v > -0.03), 12, 12)
    with pytest.raises(ValueError, match="too short"):
        walk_forward(v.iloc[:20], 12, 12)


def test_max_drawdown_and_its_ci():
    assert np.isclose(max_drawdown([0.1, -0.5, 0.2, -0.5]), 0.25 * 1.2 - 1)
    assert max_drawdown_ci(np.full(24, 0.01), n_boot=200) == {
        "lo": 0.0, "point": 0.0, "hi": 0.0, "n": 24}
    r = np.random.default_rng(1).standard_normal(120) * 0.04
    ci = max_drawdown_ci(r, n_boot=500)
    assert -1 < ci["lo"] < ci["hi"] < 0 and ci["lo"] < ci["point"]
    for bad in (r[:11], np.r_[r, np.nan]):
        with pytest.raises(ValueError):
            max_drawdown_ci(bad)


def test_report_carries_equal_weight_buy_and_hold():
    prices = _panel()
    factor = prices.pct_change(60)
    res = cross_sectional_sort_backtest(factor, prices, min_names_per_leg=4)
    monthly = np.log(prices).diff().resample("ME").sum().mean(axis=1)
    assert np.allclose(res.benchmark_returns, monthly.loc[res.benchmark_returns.index])
    assert res.benchmark_returns.index.equals(res.portfolio_returns.index)
    assert "buy_and_hold_ew" in res.report(n_boot=50)


def test_signal_one_bar_early_is_caught_and_later_data_cannot_reach_back():
    prices = _panel()
    monthly = np.log(prices).diff().resample("ME").sum()
    # What the harness would see if a signal were stamped one bar (month) early:
    # next month's return, known at this month's end.
    early = monthly.shift(-1).reindex(prices.index, method="bfill")
    on_time = monthly.reindex(prices.index, method="bfill")
    run = lambda f, p: cross_sectional_sort_backtest(f, p, min_names_per_leg=4)
    assert run(early, prices).stats()["sharpe"] > 5 > 1.5 > abs(run(on_time, prices).stats()["sharpe"])

    cut = pd.Timestamp("2013-06-30")
    future = prices.index > cut
    p2, f2 = prices.copy(), on_time.copy()
    p2[future] = p2[future] * 3
    f2[future] = -f2[future]
    a = run(on_time, prices).portfolio_returns
    b = run(f2, p2).portfolio_returns
    assert a[:cut].equals(b[:cut]) and not a[cut:].iloc[1:].equals(b[cut:].iloc[1:])
