"""load_prices must never cache an empty download."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from fractal_trading import data


def test_empty_download_raises_and_caches_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(data.yf, "download",
                        lambda *a, **k: pd.DataFrame({"Close": pd.Series(dtype=float)}))
    with pytest.raises(RuntimeError, match="no Close data"):
        data.load_prices(["SPY"], "2020-01-01", "2020-02-01")
    assert list(tmp_path.iterdir()) == []


def test_good_download_is_cached_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    idx = pd.date_range("2020-01-01", periods=3)
    calls = []

    def download(*a, **k):
        calls.append(1)
        return pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=idx)

    monkeypatch.setattr(data.yf, "download", download)
    first = data.load_prices(["SPY"], "2020-01-01", "2020-02-01")
    again = data.load_prices(["SPY"], "2020-01-01", "2020-02-01")
    assert len(calls) == 1 and first["SPY"].tolist() == again["SPY"].tolist() == [1.0, 2.0, 3.0]
    assert [p.suffix for p in tmp_path.iterdir()] == [".parquet"]
