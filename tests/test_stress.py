import numpy as np
import pandas as pd
import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.pipeline import run_pipeline
from quantranker.report import replace_block
from quantranker.stress import (
    EPISODES,
    STRESS_END,
    STRESS_START,
    Episode,
    _max_dd,
    episode_table,
    realized_vol,
    run_stress,
    tail_table,
    update_stress_readme,
    vol_regime_table,
)


def _periods(net, market, start="2020-01-02", freq="10B"):
    idx = pd.date_range(start, periods=len(net), freq=freq)
    return pd.DataFrame({"net": net, "market": market}, index=idx)


def test_episode_names_unique_and_dates_ordered():
    assert len({e.name for e in EPISODES}) == len(EPISODES)
    for e in EPISODES:
        assert pd.Timestamp(e.start) < pd.Timestamp(e.end)


def test_max_dd_counts_a_first_period_loss():
    assert _max_dd(pd.Series([-0.10, 0.05])) == pytest.approx(-0.10)
    assert _max_dd(pd.Series([0.10, -0.10, 0.02])) == pytest.approx(-0.10)
    assert _max_dd(pd.Series([0.01, 0.02])) == pytest.approx(0.0)
    assert np.isnan(_max_dd(pd.Series(dtype=float)))


def test_episode_table_compounds_and_skips_thin_windows():
    per = _periods([0.02, -0.01, 0.03, 0.01], [-0.05, -0.02, 0.04, 0.0])
    ep = Episode("test", str(per.index[0].date()), str(per.index[2].date()), "n")
    outside = Episode("outside", "1999-01-01", "1999-12-31", "n")
    one = Episode("one", str(per.index[3].date()), str(per.index[3].date()), "n")
    t = episode_table(per, None, [ep, outside, one])
    assert list(t["episode"]) == ["test"]
    r = t.iloc[0]
    assert r["n_periods"] == 3
    assert r["strategy"] == pytest.approx(1.02 * 0.99 * 1.03 - 1)
    assert r["market"] == pytest.approx(0.95 * 0.98 * 1.04 - 1)
    assert r["worst_period"] == pytest.approx(-0.01)
    assert r["hit_rate"] == pytest.approx(2 / 3)


def test_tail_table_groups():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.03, 200)
    per = _periods(0.5 * m + rng.normal(0, 0.01, 200), m)
    t = tail_table(per).set_index("group")
    worst = t.loc["Market's worst 10% of periods"]
    best = t.loc["Market's best 10% of periods"]
    assert worst["n_periods"] == pytest.approx(20, abs=2) and worst["market"] < 0 < best["market"]
    assert t.loc["Market down (all)", "market"] < 0 <= t.loc["Market up (all)", "market"]
    assert t.loc["All periods", "n_periods"] == 200
    assert tail_table(per.iloc[:10]).empty


def test_realized_vol_is_point_in_time():
    md = synthetic_market(n_tickers=10, n_days=400, seed=3)
    full = realized_vol(md.close)
    cut = realized_vol(md.truncate(md.close.index[250]).close)
    pd.testing.assert_series_equal(full.loc[: cut.index[-1]], cut, check_names=False)


def test_vol_regime_buckets_use_trailing_vol():
    idx = pd.date_range("2020-01-02", periods=60, freq="10B")
    per = pd.DataFrame({"net": 0.01, "market": 0.0}, index=idx)
    per.iloc[::2, 0] = 0.02
    vol = pd.Series(np.where(np.arange(60) < 20, 0.10, np.where(np.arange(60) < 40, 0.20, 0.40)), index=idx)
    t = vol_regime_table(per, vol, 25.2).set_index("regime")
    assert list(t["n_periods"]) == [20, 20, 20]
    assert t.index[0].startswith("Calm") and t.index[-1].startswith("Stressed")


def test_run_stress_end_to_end(tmp_path):
    md = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=4)
    cfg = Config()
    cfg.cv.n_splits, cfg.cv.min_train_days, cfg.model.n_estimators = 2, 500, 20
    res = run_pipeline(md, cfg, log=lambda _: None, lean=True)
    d0 = res.backtests["lambdarank"].periods.index
    eps = [Episode("mid", str(d0[5].date()), str(d0[15].date()), "synthetic")]
    out = run_stress(res, md, cfg.labels.horizon, tmp_path, episodes=eps)
    assert out["signals"]["lambdarank"]["episodes"][0]["n_periods"] >= 2
    assert (tmp_path / "stress.json").exists() and (tmp_path / "stress.md").exists()
    assert (tmp_path / "stress.png").exists()
    readme = tmp_path / "README.md"
    readme.write_text(f"a\n{STRESS_START}\nPLACEHOLDER\n{STRESS_END}\nb\n")
    update_stress_readme(readme, tmp_path / "stress.json")
    txt = readme.read_text()
    assert "PLACEHOLDER" not in txt and "named episodes" in txt and txt.startswith("a\n") and txt.endswith("b\n")
    with pytest.raises(ValueError):
        replace_block(tmp_path / "stress.md", STRESS_START, STRESS_END, "x")
