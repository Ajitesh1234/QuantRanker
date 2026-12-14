import numpy as np
import pandas as pd
import pytest

from quantranker.backtest import run_backtest, select_weights
from quantranker.config import BacktestConfig


def _universe(n=100, seed=0):
    rng = np.random.default_rng(seed)
    t = [f"T{i:03d}" for i in range(n)]
    sectors = pd.Series([f"S{i % 5}" for i in range(n)], index=t)
    score = pd.Series(rng.standard_normal(n), index=t)
    beta = pd.Series(rng.uniform(0.5, 1.8, n), index=t)
    vol = pd.Series(rng.uniform(0.01, 0.04, n), index=t)
    return score, sectors, beta, vol


def test_weights_are_two_sided_with_requested_gross():
    score, sectors, beta, vol = _universe()
    cfg = BacktestConfig(beta_neutral=False, sector_neutral=False, quantile=0.1)
    w = select_weights(score, sectors, beta, vol, cfg)
    assert w[w > 0].sum() == pytest.approx(0.5) and w[w < 0].sum() == pytest.approx(-0.5)
    assert set(w[w > 0].index) == set(score.nlargest(10).index)
    assert set(w[w < 0].index) == set(score.nsmallest(10).index)


def test_beta_neutral_weights_have_zero_beta():
    score, sectors, beta, vol = _universe()
    # make longs systematically higher beta so neutralisation has real work to do
    beta = beta + 0.5 * score.rank(pct=True)
    cfg = BacktestConfig(beta_neutral=True, sector_neutral=False)
    w = select_weights(score, sectors, beta, vol, cfg)
    assert float((w * beta.reindex(w.index)).sum()) == pytest.approx(0.0, abs=1e-9)
    off = BacktestConfig(beta_neutral=False, sector_neutral=False)
    w0 = select_weights(score, sectors, beta, vol, off)
    assert abs(float((w0 * beta.reindex(w0.index)).sum())) > 0.05


def test_sector_neutral_selection_balances_every_sector():
    score, sectors, beta, vol = _universe()
    w = select_weights(score, sectors, beta, vol, BacktestConfig(beta_neutral=False, sector_neutral=True))
    sec = sectors.reindex(w.index)
    longs = (w > 0).groupby(sec).sum()
    shorts = (w < 0).groupby(sec).sum()
    assert (longs == shorts).all() and (longs > 0).all()


def test_inverse_vol_weights_favour_calm_names():
    score, sectors, beta, vol = _universe()
    cfg = BacktestConfig(beta_neutral=False, sector_neutral=False, weighting="inv_vol")
    w = select_weights(score, sectors, beta, vol, cfg)
    longs = w[w > 0]
    assert longs.corr(1 / vol.reindex(longs.index)) == pytest.approx(1.0)


def _toy(n_dates=60, n=60, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    t = [f"T{i:03d}" for i in range(n)]
    fwd = pd.DataFrame(rng.normal(0.002, 0.04, (n_dates, n)), index=dates, columns=t)
    sectors = pd.Series([f"S{i % 4}" for i in range(n)], index=t)
    beta = pd.DataFrame(1.0, index=dates, columns=t)
    vol = pd.DataFrame(0.02, index=dates, columns=t)
    return dates, t, fwd, sectors, beta, vol


def _flat(dates, t, values):
    idx = pd.MultiIndex.from_product([dates, t], names=["date", "ticker"])
    return pd.Series(np.asarray(values).ravel(), index=idx)


def test_cost_accounting_identity_and_first_period_turnover():
    dates, t, fwd, sectors, beta, vol = _toy()
    cfg = BacktestConfig(cost_bps=10, borrow_bps_annual=50, beta_neutral=False)
    scores = _flat(dates, t, np.random.default_rng(1).standard_normal((len(dates), len(t))))
    res = run_backtest(scores, fwd, sectors, beta, vol, cfg, horizon=10)
    p = res.periods
    assert p["turnover"].iloc[0] == pytest.approx(1.0)  # building the book from cash trades gross
    np.testing.assert_allclose(p["cost"], p["turnover"] * 10 / 1e4)
    np.testing.assert_allclose(p["borrow"], 0.5 * 50 / 1e4 * 10 / 252)
    np.testing.assert_allclose(p["net"], p["gross"] - p["cost"] - p["borrow"])


def test_static_scores_mean_only_drift_turnover_after_first_rebalance():
    dates, t, fwd, sectors, beta, vol = _toy()
    cfg = BacktestConfig(beta_neutral=False)
    row = np.random.default_rng(2).standard_normal(len(t))
    scores = _flat(dates, t, np.tile(row, (len(dates), 1)))
    p = run_backtest(scores, fwd, sectors, beta, vol, cfg, horizon=10).periods
    assert p["turnover"].iloc[1:].max() < 0.35  # only price drift, no re-picking


def test_foresight_wins_and_anti_foresight_loses():
    dates, t, fwd, sectors, beta, vol = _toy()
    cfg = BacktestConfig(beta_neutral=False)
    good = run_backtest(_flat(dates, t, fwd.to_numpy()), fwd, sectors, beta, vol, cfg, 10)
    bad = run_backtest(_flat(dates, t, -fwd.to_numpy()), fwd, sectors, beta, vol, cfg, 10)
    assert good.stats["total_return"] > 0.3 and bad.stats["total_return"] < 0
    assert good.stats["sharpe"] > 3


def test_random_scores_earn_nothing_and_have_no_market_exposure():
    dates, t, fwd, sectors, beta, vol = _toy(n_dates=1500, n=80, seed=5)
    cfg = BacktestConfig(cost_bps=0, borrow_bps_annual=0)
    scores = _flat(dates, t, np.random.default_rng(9).standard_normal((len(dates), len(t))))
    res = run_backtest(scores, fwd, sectors, beta, vol, cfg, 10)
    assert abs(res.stats["vs_universe"]["alpha_t"]) < 3
    assert abs(res.stats["vs_universe"]["beta"]) < 0.15


def test_offsets_pick_different_rebalance_dates_and_missing_returns_are_counted():
    dates, t, fwd, sectors, beta, vol = _toy(n_dates=80)
    cfg = BacktestConfig(beta_neutral=False)
    scores = _flat(dates, t, np.random.default_rng(4).standard_normal((len(dates), len(t))))
    a = run_backtest(scores, fwd, sectors, beta, vol, cfg, horizon=10, offset=0).periods
    b = run_backtest(scores, fwd, sectors, beta, vol, cfg, horizon=10, offset=3).periods
    assert a.index[0] == dates[0] and b.index[0] == dates[3]
    holey = fwd.copy()
    holey.iloc[0, :] = np.nan  # no forward return for anyone on the first rebalance date
    res = run_backtest(scores, holey, sectors, beta, vol, cfg, horizon=10)
    assert res.periods["n_missing_ret"].iloc[0] == res.periods["n_long"].iloc[0] + res.periods["n_short"].iloc[0]
    assert res.stats["missing_return_positions"] == res.periods["n_missing_ret"].sum() > 0


def _persistent_scores(n_dates=120, n=100, noise=0.35, seed=3):
    """A slowly-moving 'true' score plus fresh noise each day: realistic churn without a buffer."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    t = [f"T{i:03d}" for i in range(n)]
    base = rng.standard_normal(n)
    raw = base + noise * rng.standard_normal((n_dates, n))
    sectors = pd.Series([f"S{i % 4}" for i in range(n)], index=t)
    fwd = pd.DataFrame(rng.normal(0.0, 0.03, (n_dates, n)), index=dates, columns=t)
    beta = pd.DataFrame(1.0, index=dates, columns=t)
    vol = pd.DataFrame(0.02, index=dates, columns=t)
    return dates, t, raw, sectors, fwd, beta, vol


def test_rank_buffer_cuts_turnover_without_changing_book_size():
    dates, t, raw, sectors, fwd, beta, vol = _persistent_scores()
    scores = _flat(dates, t, raw)
    plain = BacktestConfig(beta_neutral=False, rank_buffer=0.0, cost_bps=0, borrow_bps_annual=0)
    sticky = BacktestConfig(beta_neutral=False, rank_buffer=0.10, cost_bps=0, borrow_bps_annual=0)
    a = run_backtest(scores, fwd, sectors, beta, vol, plain, horizon=10).periods
    b = run_backtest(scores, fwd, sectors, beta, vol, sticky, horizon=10).periods
    assert b["turnover"].iloc[1:].mean() < 0.8 * a["turnover"].iloc[1:].mean()
    assert (a["n_long"] == b["n_long"]).all() and (a["n_short"] == b["n_short"]).all()


def test_rank_buffer_keeps_a_slightly_slipping_incumbent_but_not_a_collapsed_one():
    score, sectors, beta, vol = _universe(n=100)
    cfg = BacktestConfig(beta_neutral=False, sector_neutral=False, quantile=0.10, rank_buffer=0.10)
    first = select_weights(score, sectors, beta, vol, cfg)
    longs = list(first[first > 0].index)
    best = score.loc[longs].idxmax()
    worst_long = score.loc[longs].idxmin()
    slipped = score.copy()
    # worst incumbent falls just below the top-10 cut (still inside the top 20%): must be kept
    slipped[worst_long] = score.sort_values().iloc[-13]
    # best incumbent collapses to the middle of the pack: must be dropped
    slipped[best] = score.median()
    second = select_weights(slipped, sectors, beta, vol, cfg, prev=first)
    new_longs = set(second[second > 0].index)
    assert worst_long in new_longs and best not in new_longs
    assert len(new_longs) == len(longs)


def test_rank_buffer_is_validated():
    score, sectors, beta, vol = _universe()
    with pytest.raises(ValueError, match="rank_buffer"):
        select_weights(score, sectors, beta, vol, BacktestConfig(rank_buffer=0.35))
