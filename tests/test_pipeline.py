"""Whole-pipeline validation on synthetic worlds where the right answer is known.

* no predictable signal        -> IC ~ 0, no alpha, no market exposure (even though the market
                                  drifts up and high-beta stocks earn more: a vol/beta bet must
                                  not look like skill)
* planted signal               -> the pipeline must find it
* planted signal + placebo     -> shuffling the *training* labels must erase it (no leakage)
"""

import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.pipeline import MODEL_NAME, run_pipeline, save_results


def _run(signal, seed, placebo=False):
    md = synthetic_market(n_tickers=60, n_days=1800, signal=signal, seed=seed)
    cfg = Config()
    cfg.cv.n_splits, cfg.cv.min_train_days = 4, 600
    return run_pipeline(md, cfg, placebo=placebo, log=lambda _: None)


@pytest.fixture(scope="module")
def no_signal():
    return _run(0.0, seed=1)


@pytest.fixture(scope="module")
def planted():
    return _run(3.0, seed=1)


def test_no_signal_world_finds_nothing(no_signal):
    s = no_signal.metrics["signals"][MODEL_NAME]["ic_raw"]
    assert abs(s["mean"]) < 0.03 and abs(s["t_stat"]) < 2.5
    assert s["ci_lo"] < 0 < s["ci_hi"]
    bt = no_signal.metrics["backtest"][MODEL_NAME]
    assert abs(bt["vs_universe"]["alpha_t"]) < 2.5
    assert abs(bt["avg_beta_exposure"]) < 0.02  # portfolio is beta neutral by construction
    assert abs(bt["vs_universe"]["beta"]) < 0.15  # ...and realised returns confirm it
    assert bt["sharpe"] < 1.0


def test_planted_signal_is_recovered(planted):
    s = planted.metrics["signals"][MODEL_NAME]["ic_raw"]
    assert s["mean"] > 0.03 and s["t_stat"] > 2.5 and s["ci_lo"] > 0
    assert planted.metrics["signals"][MODEL_NAME]["decile_spread_bps"] > 0
    assert planted.metrics["backtest"][MODEL_NAME]["sharpe"] > 0.5


def test_placebo_erases_the_planted_signal():
    res = _run(3.0, seed=1, placebo=True)
    s = res.metrics["signals"][MODEL_NAME]["ic_raw"]
    assert s["mean"] < 0.03 and s["t_stat"] < 2.5 and res.metrics["meta"]["placebo"] is True


def test_out_of_sample_scores_never_touch_training_dates(planted):
    oos = planted.oos
    day = oos.index.get_level_values(0).to_series(index=oos.index)
    bounds = day.groupby(oos["fold"]).agg(["min", "max"])
    for prev_end, next_start in zip(bounds["max"], bounds["min"].iloc[1:]):
        assert prev_end < next_start


def test_every_rebalance_phase_is_reported_and_consistent(planted):
    ps = planted.metrics["phase_sharpe"]
    assert len(ps["all"]) == 10 and ps["min"] <= ps["median"] <= ps["max"]
    assert ps["all"][0] == pytest.approx(planted.metrics["backtest"][MODEL_NAME]["sharpe"])


def test_baselines_survive_excluding_their_feature_columns():
    md = synthetic_market(n_tickers=40, n_days=1300, signal=1.0, seed=2)
    cfg = Config()
    cfg.cv.n_splits, cfg.cv.min_train_days, cfg.model.n_estimators = 3, 500, 30
    cfg.features.exclude = ["mom_12_1", "rev_1m"]
    res = run_pipeline(md, cfg, log=lambda _: None)
    assert res.oos["momentum_12_1"].notna().all() and res.oos["reversal_1m"].notna().all()
    assert "reversal_1m" in res.metrics["backtest"]


def test_results_are_saved_and_importance_sums_to_one(planted, tmp_path):
    out = save_results(planted, tmp_path / "r")
    assert (out / "metrics.json").exists() and (out / "backtest_periods.csv").exists()
    assert sum(planted.metrics["importance"].values()) == pytest.approx(1.0)
