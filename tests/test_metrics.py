import numpy as np
import pandas as pd
import pytest

from quantranker import metrics as M


def _panel(n_dates=300, n_names=50, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=n_dates), [f"T{i}" for i in range(n_names)]],
        names=["date", "ticker"],
    )
    return idx, rng


def test_ic_is_one_for_perfect_and_minus_one_for_inverted_scores():
    idx, rng = _panel()
    y = pd.Series(rng.standard_normal(len(idx)), index=idx)
    assert M.daily_rank_ic(y, y).round(10).eq(1.0).all()
    assert M.daily_rank_ic(-y, y).round(10).eq(-1.0).all()
    assert M.daily_rank_ic(np.exp(y), y).round(10).eq(1.0).all()  # invariant to monotone maps


def test_ic_of_random_scores_is_centred_on_zero():
    idx, rng = _panel(n_dates=600)
    y = pd.Series(rng.standard_normal(len(idx)), index=idx)
    s = pd.Series(rng.standard_normal(len(idx)), index=idx)
    ic = M.daily_rank_ic(s, y)
    se = (1 / np.sqrt(50)) / np.sqrt(len(ic))  # std error of a mean IC from 50 names x 600 days
    assert abs(ic.mean()) < 4 * se
    assert ic.std() == pytest.approx(1 / np.sqrt(50), rel=0.15)


def test_ic_summary_flags_overlap_and_brackets_the_mean():
    idx, rng = _panel(n_dates=400)
    y = pd.Series(rng.standard_normal(len(idx)), index=idx)
    s = y * 0.3 + pd.Series(rng.standard_normal(len(idx)), index=idx)
    out = M.ic_summary(M.daily_rank_ic(s, y), horizon=10)
    assert out["ci_lo"] < out["mean"] < out["ci_hi"]
    assert out["mean"] > 0.15 and out["t_stat"] > 5 and 0.5 < out["hit_rate"] <= 1.0


def test_block_bootstrap_ci_widens_with_autocorrelation():
    rng = np.random.default_rng(1)
    iid = rng.standard_normal(1000)
    ar = np.zeros(1000)
    for t in range(1, 1000):
        ar[t] = 0.9 * ar[t - 1] + rng.standard_normal()
    w_iid = np.subtract(*M.block_bootstrap_ci(iid, block=1)[::-1])
    w_blk = np.subtract(*M.block_bootstrap_ci(ar / ar.std(), block=30)[::-1])
    w_naive = np.subtract(*M.block_bootstrap_ci(ar / ar.std(), block=1)[::-1])
    assert w_blk > 2 * w_naive  # ignoring serial correlation understates uncertainty
    assert w_iid < 0.2


def test_decile_returns_increase_with_score():
    idx, rng = _panel()
    s = pd.Series(rng.standard_normal(len(idx)), index=idx)
    y = 0.01 * s + 0.01 * pd.Series(rng.standard_normal(len(idx)), index=idx)
    d = M.decile_returns(s, y)
    assert len(d) == 10 and d.iloc[-1] > d.iloc[0]
    assert M.monotonicity(d) > 0.9


def test_performance_stats_on_known_series():
    r = pd.Series([0.01] * 26)  # 1% per period, 26 periods/yr (10-day horizon)
    st = M.performance_stats(r, 26)
    assert st["total_return"] == pytest.approx(1.01**26 - 1)
    assert st["cagr"] == pytest.approx(1.01**26 - 1)
    assert st["max_drawdown"] == 0 and st["hit_rate"] == 1.0


def test_max_drawdown_and_cagr():
    r = pd.Series([0.10, -0.20, 0.05, 0.05])
    st = M.performance_stats(r, 4)
    assert st["max_drawdown"] == pytest.approx(-0.20)
    assert st["total_return"] == pytest.approx(1.1 * 0.8 * 1.05 * 1.05 - 1)


def test_alpha_beta_recovers_truth():
    rng = np.random.default_rng(3)
    m = pd.Series(rng.normal(0.002, 0.03, 2000))
    r = 0.001 + 0.7 * m + pd.Series(rng.normal(0, 0.005, 2000))
    out = M.alpha_beta(r, m, periods_per_year=26)
    assert out["beta"] == pytest.approx(0.7, abs=0.02)
    assert out["alpha_ann"] == pytest.approx(0.001 * 26, abs=0.01)
    assert out["alpha_t"] > 5 and out["r2"] > 0.8


def test_max_drawdown_counts_a_first_period_loss():
    st = M.performance_stats(pd.Series([-0.20, 0.01, 0.01, 0.01]), 4)
    assert st["max_drawdown"] == pytest.approx(-0.20)
