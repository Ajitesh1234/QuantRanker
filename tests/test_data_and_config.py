import numpy as np
import pandas as pd
import pytest

from quantranker.config import Config
from quantranker.data import MarketData, clean_market_data, load_universe, synthetic_market


def test_bundled_universe_is_clean():
    uni = load_universe("bundled")
    assert len(uni) >= 90 and uni["ticker"].is_unique
    assert uni["ticker"].str.fullmatch(r"[A-Z\-]+").all()
    assert uni["sector"].nunique() == 11


def test_synthetic_market_is_reproducible_and_valid():
    a = synthetic_market(n_tickers=10, n_days=300, seed=4)
    b = synthetic_market(n_tickers=10, n_days=300, seed=4)
    pd.testing.assert_frame_equal(a.close, b.close)
    assert (a.close > 0).all().all() and a.close.shape == (300, 10)


def test_market_data_rejects_unsorted_dates_and_missing_sectors():
    md = synthetic_market(n_tickers=5, n_days=50)
    with pytest.raises(ValueError, match="sorted"):
        MarketData(md.close.iloc[::-1], md.volume.iloc[::-1], md.sectors)
    with pytest.raises(ValueError, match="sector"):
        MarketData(md.close, md.volume, md.sectors.iloc[:2])


def test_clean_drops_thin_tickers_and_holes():
    md = synthetic_market(n_tickers=6, n_days=400, seed=1)
    close, volume = md.close.copy(), md.volume.copy()
    close.iloc[:300, 0] = np.nan  # ticker with only 100 valid days
    close.iloc[200] = np.nan  # a hole day for every ticker
    uni = pd.DataFrame({"ticker": close.columns, "sector": "X"})
    out = clean_market_data(close, volume, uni, None, min_history_days=200)
    assert close.columns[0] not in out.close.columns
    assert close.index[200] not in out.close.index


def test_config_roundtrip_and_validation(tmp_path):
    cfg = Config.from_dict({"labels": {"horizon": 5}, "backtest": {"cost_bps": 7}})
    assert cfg.labels.horizon == 5 and cfg.backtest.cost_bps == 7 and cfg.purge_days == 6
    assert Config.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="Unknown key"):
        Config.from_dict({"labels": {"horizon_days": 5}})
    with pytest.raises(ValueError, match="Unknown config section"):
        Config.from_dict({"lables": {}})


def test_shipped_config_yaml_parses():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "config.yaml"
    assert Config.from_yaml(path) == Config()  # yaml documents the defaults exactly


def test_market_data_rejects_duplicate_dates():
    md = synthetic_market(n_tickers=5, n_days=50)
    dup = pd.concat([md.close, md.close.iloc[[3]]]).sort_index()
    dupv = pd.concat([md.volume, md.volume.iloc[[3]]]).sort_index()
    with pytest.raises(ValueError, match="duplicate"):
        MarketData(dup, dupv, md.sectors)


def test_shadow_config_differs_from_default_only_in_fixed_trees():
    from quantranker.config import Config

    base, shadow = Config.from_yaml("config.yaml").to_dict(), Config.from_yaml("config_shadow.yaml").to_dict()
    diffs = {(s, k) for s in base for k in base[s] if base[s][k] != shadow[s][k]}
    assert diffs == {("model", "fixed_trees")} and shadow["model"]["fixed_trees"] == 200
