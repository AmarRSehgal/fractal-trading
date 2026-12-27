"""Trial ledger: reruns do not double-count; unsaved Sharpes count but do not disperse."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from fractal_trading.backtest import record_trial, trial_stats

R = np.random.default_rng(0).standard_normal((3, 60)) * 0.03


def test_rerun_replaces_its_row_and_new_params_add_one(tmp_path):
    ledger = tmp_path / "trials.csv"
    record_trial("03", "lookback=500 q=5", R[0], ledger)
    record_trial("03", "lookback=500 q=3", R[1], ledger)
    once = ledger.read_text()
    record_trial("03", "lookback=500 q=3", R[1], ledger)
    assert ledger.read_text() == once
    assert trial_stats(ledger)[0] == 2
    record_trial("03", "lookback=500 q=5", R[2], ledger)
    n, std = trial_stats(ledger)
    sharpes = [r.mean() / r.std(ddof=1) for r in (R[1], R[2])]
    assert n == 2 and np.isclose(std, np.std(sharpes, ddof=1), atol=1e-6)
    assert not list(tmp_path.glob("*.tmp"))


def test_empty_sharpe_rows_count_but_do_not_enter_the_dispersion(tmp_path):
    ledger = tmp_path / "trials.csv"
    record_trial("03", "a", R[0], ledger)
    record_trial("03", "b", R[1], ledger)
    _, std = trial_stats(ledger)
    with ledger.open("a") as f:
        f.write("07,leaky,,\n")
    assert trial_stats(ledger) == (3, std)
    record_trial("03", "c", R[2], ledger)
    assert trial_stats(ledger)[0] == 4 and "07,leaky,," in ledger.read_text()


def test_fails_closed_on_bad_returns_and_duplicate_rows(tmp_path):
    ledger = tmp_path / "trials.csv"
    record_trial("03", "a", R[0], ledger)
    good = ledger.read_text()
    for bad in (R[0][:23], np.r_[R[0], np.nan], np.zeros(60)):
        with pytest.raises(ValueError, match="not a recordable trial"):
            record_trial("03", "b", bad, ledger)
    assert ledger.read_text() == good
    ledger.write_text(good + good.splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        trial_stats(ledger)
