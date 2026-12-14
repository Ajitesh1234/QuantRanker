import json

import numpy as np
import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.pipeline import MODEL_NAME, run_pipeline
from quantranker.report import STUDY_END, STUDY_START, replace_block
from quantranker.study import (
    Trial,
    default_grid,
    expected_max_sharpe,
    render_study,
    run_study,
    select_trial,
    trial_config,
    update_study_readme,
)


def test_default_grid_is_the_eight_declared_trials():
    grid = default_grid()
    assert len(grid) == 8 == len({t.name for t in grid})
    assert grid[0] == Trial(10, 0.0, False)  # the default configuration comes first
    assert {t.horizon for t in grid} == {10, 21}
    assert {t.rank_buffer for t in grid} == {0.0, 0.10}


def test_trial_config_changes_only_the_three_knobs():
    base = Config()
    cfg = trial_config(base, Trial(21, 0.10, True))
    assert (cfg.labels.horizon, cfg.backtest.rank_buffer, cfg.features.residual_momentum) == (21, 0.10, True)
    assert base.labels.horizon == 10 and base.backtest.rank_buffer == 0.0  # base untouched
    changed = {("labels", "horizon"), ("backtest", "rank_buffer"), ("features", "residual_momentum")}
    a, b = base.to_dict(), cfg.to_dict()
    for section in a:
        for k in a[section]:
            if (section, k) not in changed:
                assert a[section][k] == b[section][k], (section, k)


def test_expected_max_sharpe_properties():
    assert expected_max_sharpe([0.3]) == 0.0
    assert expected_max_sharpe([]) == 0.0
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.2, 64)
    small, big = expected_max_sharpe(x[:4]), expected_max_sharpe(x)
    assert big > 0
    assert expected_max_sharpe(2 * x) == pytest.approx(2 * big)  # scales with dispersion
    # more trials with the same dispersion -> higher bar
    y = np.concatenate([x[:4], x[:4] + 1e-9])
    assert expected_max_sharpe(np.tile(x[:8], 8)) >= expected_max_sharpe(x[:8]) - 1e-9
    assert small >= 0
    assert expected_max_sharpe([0.1, np.nan, 0.2, 0.3]) == expected_max_sharpe([0.1, 0.2, 0.3])
    assert y.size == 8


def test_selection_rule_and_tie_break():
    rows = [
        {"phase_median": 0.10, "complexity": 0},
        {"phase_median": 0.30, "complexity": 2},
        {"phase_median": 0.30, "complexity": 1},  # tie -> simpler wins
        {"phase_median": float("nan"), "complexity": 0},
    ]
    assert select_trial(rows) == 2
    assert select_trial([{"phase_median": float("nan"), "complexity": 0}] * 2) == 0


def test_lean_pipeline_skips_extra_models_but_keeps_baselines(market, small_cfg):
    res = run_pipeline(market, small_cfg, log=lambda _: None, lean=True)
    assert set(res.metrics["signals"]) == {MODEL_NAME, "momentum_12_1", "reversal_1m"}
    assert "phase_sharpe" in res.metrics


def test_run_study_end_to_end_and_readme_block(tmp_path):
    dev = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=1)
    hold = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=2)
    base = Config()
    base.cv.n_splits, base.cv.min_train_days, base.model.n_estimators = 2, 500, 20
    grid = [Trial(10, 0.0, False), Trial(10, 0.10, True)]
    study = run_study(dev, hold, base, tmp_path / "study", grid=grid, log=lambda _: None)

    assert study["n_trials"] == 2 and study["selected"] in {t.name for t in grid}
    assert study["holdout"]["trial"] == study["selected"]
    assert isinstance(study["holdout"]["confirmed"], bool)
    assert (tmp_path / "study" / "study.json").exists()
    assert (tmp_path / "study" / "study.csv").exists()
    assert (tmp_path / "study" / "study.md").exists()
    assert (tmp_path / "study" / "holdout" / "equity.png").exists()
    loaded = json.loads((tmp_path / "study" / "study.json").read_text())
    assert loaded["selected"] == study["selected"]
    text = render_study(study)
    assert "all 2 are shown" in text and "Verdict" in text

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{STUDY_START}\nPLACEHOLDER_TEXT\n{STUDY_END}\noutro\n")
    update_study_readme(readme, tmp_path / "study" / "study.json")
    out = readme.read_text()
    assert "PLACEHOLDER_TEXT" not in out and "intro" in out and "outro" in out and "Verdict" in out


def test_run_study_without_holdout(tmp_path):
    dev = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=1)
    base = Config()
    base.cv.n_splits, base.cv.min_train_days, base.model.n_estimators = 2, 500, 20
    study = run_study(dev, None, base, tmp_path, grid=[Trial(10, 0.0, False)], log=lambda _: None)
    assert study["holdout"] is None and "Verdict" not in render_study(study)


def test_replace_block_requires_markers(tmp_path):
    p = tmp_path / "r.md"
    p.write_text("nothing here")
    with pytest.raises(ValueError):
        replace_block(p, STUDY_START, STUDY_END, "x")


def _small_base():
    base = Config()
    base.cv.n_splits, base.cv.min_train_days, base.model.n_estimators = 2, 500, 20
    return base


def test_common_window_aligns_trials_with_different_warmups():
    from quantranker.study import common_window

    dev = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=1)
    base = _small_base()
    cfgs = [trial_config(base, t) for t in (Trial(10, 0.0, False), Trial(21, 0.0, True))]
    from quantranker.labels import build_panel
    from quantranker.pipeline import oos_span

    spans = [oos_span(build_panel(dev, c.features, c.labels), c) for c in cfgs]
    assert spans[0] != spans[1]  # without alignment the trials would cover different dates
    start, end = common_window(dev, cfgs)
    assert start == max(s[0] for s in spans) and end == min(s[1] for s in spans)
    for c in cfgs:
        res = run_pipeline(dev, c, log=lambda _: None, lean=True, oos_window=(start, end))
        assert res.metrics["meta"]["oos_start"] >= str(start.date())
        assert res.metrics["meta"]["oos_end"] <= str(end.date())


def test_holdout_is_one_shot(tmp_path):
    dev = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=1)
    hold = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=2)
    grid = [Trial(10, 0.0, False)]
    run_study(dev, hold, _small_base(), tmp_path, grid=grid, log=lambda _: None)
    selection = json.loads((tmp_path / "study.json").read_text())
    assert selection["selected"] == "h10-buf0-base"
    with pytest.raises(RuntimeError, match="one-shot"):
        run_study(dev, hold, _small_base(), tmp_path, grid=grid, log=lambda _: None)
    run_study(dev, hold, _small_base(), tmp_path, grid=grid, log=lambda _: None, force_holdout=True)


def test_selection_is_on_disk_before_the_holdout_runs(tmp_path):
    dev = synthetic_market(n_tickers=30, n_days=1300, signal=2.0, seed=1)
    seen = {}

    def log(msg: str) -> None:
        if "one-shot holdout run" in msg:
            seen["json"] = json.loads((tmp_path / "study.json").read_text())

    run_study(dev, dev, _small_base(), tmp_path, grid=[Trial(10, 0.0, False)], log=log)
    assert seen["json"]["selected"] == "h10-buf0-base" and seen["json"]["holdout"] is None


def test_holdout_universe_excludes_bundled_names_and_share_class_twins(monkeypatch):
    import pandas as pd

    from quantranker import data

    fake = pd.DataFrame(
        {"ticker": ["AAPL", "GOOG", "GOOGL", "FOX", "FOXA", "BRK.B", "ZZZ"], "sector": ["x"] * 7}
    )
    monkeypatch.setattr(data, "_fetch_sp500", lambda: fake.copy())
    held = set(data.load_universe("sp500_holdout")["ticker"])
    bundled = set(data.load_universe("bundled")["ticker"])
    assert not held & bundled
    assert not held & data.SHARE_CLASS_TWINS
    assert "ZZZ" in held and "FOXA" in held


def test_exclude_applies_to_residual_momentum(market):
    from quantranker.config import FeatureConfig, LabelConfig
    from quantranker.labels import build_panel

    fc = FeatureConfig(residual_momentum=True, exclude=["resmom_6_1"])
    panel = build_panel(market, fc, LabelConfig())
    assert "resmom_12_1_cs" in panel.X.columns and "resmom_6_1_cs" not in panel.X.columns
