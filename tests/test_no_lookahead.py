"""The tests that matter most: nothing computed at date t may depend on data after t."""

import numpy as np
import pandas as pd

from quantranker.config import Config
from quantranker.data import MarketData
from quantranker.features import raw_features
from quantranker.labels import build_panel, forward_returns

CUT = 700  # index position of the "present" in the 900-day fixture


def _perturb_future(md: MarketData, cut: int, seed: int = 0) -> MarketData:
    """Replace every price/volume after position ``cut`` with unrelated garbage."""
    rng = np.random.default_rng(seed)
    close, volume = md.close.copy(), md.volume.copy()
    close.iloc[cut + 1 :] = close.iloc[cut + 1 :] * rng.uniform(0.2, 5.0, close.iloc[cut + 1 :].shape)
    volume.iloc[cut + 1 :] = volume.iloc[cut + 1 :] * rng.uniform(0.1, 10.0, volume.iloc[cut + 1 :].shape)
    return MarketData(close, volume, md.sectors, md.benchmark)


def test_raw_features_ignore_the_future(market):
    cut_date = market.close.index[CUT]
    a = raw_features(market.close, market.volume)
    b_md = _perturb_future(market, CUT)
    b = raw_features(b_md.close, b_md.volume)
    for name in a:
        left, right = a[name].loc[:cut_date], b[name].loc[:cut_date]
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-12, obj=name)


def test_model_inputs_ignore_the_future(market):
    """Full panel features at dates <= T are identical whether or not the future exists."""
    cfg = Config()
    cut_date = market.close.index[CUT]
    full = build_panel(market, cfg.features, cfg.labels).X
    trunc = build_panel(market.truncate(cut_date), cfg.features, cfg.labels).X
    garbage = build_panel(_perturb_future(market, CUT), cfg.features, cfg.labels).X
    ref = full.loc[full.index.get_level_values(0) <= cut_date]
    pd.testing.assert_frame_equal(ref, trunc, check_exact=False, rtol=1e-9, atol=1e-12)
    pd.testing.assert_frame_equal(
        ref, garbage.loc[garbage.index.get_level_values(0) <= cut_date], check_exact=False, rtol=1e-9, atol=1e-12
    )


def test_label_timing_is_next_close_to_horizon_close(market):
    lag, h = 1, 10
    fwd = forward_returns(market.close, h, lag)
    t = 100
    d = market.close.index[t]
    expected = market.close.iloc[t + lag + h] / market.close.iloc[t + lag] - 1
    pd.testing.assert_series_equal(fwd.loc[d], expected, check_names=False)
    # the signal-day close itself must not enter the label at all
    bumped = market.close.copy()
    bumped.iloc[t] = bumped.iloc[t] * 3
    pd.testing.assert_series_equal(forward_returns(bumped, h, lag).loc[d], fwd.loc[d])


def test_last_dates_are_unlabeled_not_filled(market):
    cfg = Config()
    panel = build_panel(market, cfg.features, cfg.labels)
    last_dates = panel.X.index.get_level_values(0).unique()[-(cfg.labels.lag + cfg.labels.horizon) :]
    assert not panel.labeled.loc[panel.X.index.get_level_values(0).isin(last_dates)].any()


def test_targets_are_sector_and_market_neutral(market):
    cfg = Config()
    panel = build_panel(market, cfg.features, cfg.labels)
    y = panel.y[panel.labeled]
    sector = market.sectors.reindex(y.index.get_level_values(1)).to_numpy()
    per_sector_mean = y["fwd_resid"].groupby([y.index.get_level_values(0), sector]).mean()
    assert per_sector_mean.abs().max() < 1e-12
    # after neutralisation, targets are uncorrelated with beta in the cross-section
    beta_rank = panel.aux.loc[y.index, "beta"].groupby(level=0).rank(pct=True)
    corr = y["target_pct"].groupby(level=0).corr(beta_rank).mean()
    assert abs(corr) < 0.05
    assert set(np.unique(y["grade"])) == set(range(cfg.labels.n_grades))


def test_features_are_cross_sectional_ranks(market):
    cfg = Config()
    X = build_panel(market, cfg.features, cfg.labels).X
    assert X.min().min() >= -0.5 and X.max().max() <= 0.5
    per_date_mean = X.groupby(level=0).mean()
    assert per_date_mean.abs().max().max() < 0.02  # ranks are centred every single day


def test_residual_momentum_is_point_in_time_and_opt_in(market):
    from quantranker.features import EXTRA_FEATURES, raw_features

    cut_date = market.close.index[CUT]
    a = raw_features(market.close, market.volume)
    b_md = _perturb_future(market, CUT, seed=5)
    b = raw_features(b_md.close, b_md.volume)
    windows = {"resmom_12_1": 231, "resmom_6_1": 105}
    for name in EXTRA_FEATURES:
        left, right = a[name].loc[:cut_date], b[name].loc[:cut_date]
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-9, atol=1e-12)
        warmup = 120 + 21 + windows[name] - 2  # beta window + skipped month + feature window
        assert a[name].iloc[:warmup].isna().all().all()
        assert a[name].iloc[-1].notna().all()

    cfg = Config()
    base = build_panel(market, cfg.features, cfg.labels).X
    cfg.features.residual_momentum = True
    plus = build_panel(market, cfg.features, cfg.labels).X
    assert plus.shape[1] == base.shape[1] + 2 and {"resmom_12_1_cs", "resmom_6_1_cs"} <= set(plus.columns)
    assert plus.min().min() >= -0.5 and plus.max().max() <= 0.5
