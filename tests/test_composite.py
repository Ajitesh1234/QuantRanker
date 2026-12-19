"""The fixed-weight factor composite: a rule-based benchmark the learned model has to beat."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.edgar import FIELDS, FundData
from quantranker.labels import build_panel
from quantranker.pipeline import COMPOSITE, COMPOSITE_NEEDS, factor_composite, run_pipeline


def _fake_fundamentals(md, seed=0):
    rng = np.random.default_rng(seed)
    idx, cols = md.close.index, md.close.columns
    g = {k: pd.DataFrame(rng.normal(1, 0.3, md.close.shape), index=idx, columns=cols) for k in FIELDS}
    g["mcap"] = pd.DataFrame(np.exp(rng.normal(5, 1, md.close.shape)), index=idx, columns=cols)
    g["age"] = pd.DataFrame(10.0, index=idx, columns=cols)
    md.fundamentals = FundData(g)
    return md


def _panel(rng_seed: int = 0, n: int = 30):
    rng = np.random.default_rng(rng_seed)
    idx = pd.MultiIndex.from_product([pd.to_datetime(["2020-01-02", "2020-01-03"]), [f"T{i}" for i in range(n)]])
    cols = {c: rng.uniform(-0.5, 0.5, len(idx)) for c in COMPOSITE_NEEDS}
    x = pd.DataFrame(cols, index=idx)
    mom = pd.DataFrame({"mom_12_1_cs": rng.uniform(-0.5, 0.5, len(idx))}, index=idx)
    return SimpleNamespace(X=x, baselines=mom)


def _expected(panel) -> pd.Series:
    x, m = panel.X, panel.baselines["mom_12_1_cs"]
    raw = [
        (x["ep_cs"] + x["bp_cs"]) / 2,
        (x["roe_cs"] + x["gpa_cs"] - x["accruals_cs"]) / 3,
        -x["asset_growth_cs"],
        m,
    ]
    return sum(r / r.groupby(level=0).transform("std") for r in raw) / 4


def test_composite_matches_the_stated_formula_with_distinct_inputs():
    panel = _panel()
    assert np.allclose(factor_composite(panel).to_numpy(), _expected(panel).to_numpy())


@pytest.mark.parametrize(
    "col, sign",
    [("ep_cs", 1), ("bp_cs", 1), ("roe_cs", 1), ("gpa_cs", 1), ("accruals_cs", -1), ("asset_growth_cs", -1)],
)
def test_each_input_moves_the_score_in_its_published_direction(col, sign):
    """Cheap, profitable, low-accrual and low-investment names must score higher (fixed from the literature)."""
    panel = _panel(1)
    base = factor_composite(panel)
    panel.X[col] = panel.X[col] + 0.3  # raise this one input for every name: spread is unchanged
    assert np.sign((factor_composite(panel) - base).mean()) == sign


def test_momentum_raises_the_score():
    panel = _panel(2)
    base = factor_composite(panel)
    panel.baselines["mom_12_1_cs"] = panel.baselines["mom_12_1_cs"] + 0.3
    assert (factor_composite(panel) - base).mean() > 0


def test_each_pillar_carries_equal_weight_whatever_its_number_of_inputs():
    """Averaging ranks shrinks their spread; the unit scaling must undo that. Rescaling one pillar changes nothing."""
    panel = _panel(3)
    base = factor_composite(panel)
    for c in ("roe_cs", "gpa_cs", "accruals_cs"):
        panel.X[c] = panel.X[c] * 5.0
    assert np.allclose(factor_composite(panel).to_numpy(), base.to_numpy())


def test_a_pillar_with_nothing_known_on_a_date_contributes_zero_not_nan():
    panel = _panel(4)
    panel.X[["ep_cs", "bp_cs"]] = 0.0  # no value information at all
    out = factor_composite(panel)
    assert out.notna().all()


def test_composite_is_absent_without_fundamentals():
    md = synthetic_market(n_tickers=30, n_days=600, seed=1)
    cfg = Config()
    assert factor_composite(build_panel(md, cfg.features, cfg.labels)) is None


def test_pipeline_adds_the_composite_only_when_fundamentals_are_on():
    cfg = Config()
    cfg.cv.n_splits, cfg.cv.min_train_days = 3, 400
    plain = run_pipeline(synthetic_market(n_tickers=40, n_days=1100, seed=2), cfg, log=lambda _: None, lean=True)
    assert COMPOSITE not in plain.metrics["signals"] and "phase_sharpe_composite" not in plain.metrics

    cfg.features.fundamentals = True
    md = _fake_fundamentals(synthetic_market(n_tickers=40, n_days=1100, seed=2))
    res = run_pipeline(md, cfg, log=lambda _: None, lean=True)
    assert COMPOSITE in res.metrics["signals"] and COMPOSITE in res.backtests
    ps = res.metrics["phase_sharpe_composite"]
    assert len(ps["all"]) == cfg.labels.horizon and ps["min"] <= ps["median"] <= ps["max"]
    assert res.oos[COMPOSITE].notna().all()


def test_sp500_dedup_universe_drops_second_share_classes_and_names_without_a_market_value(monkeypatch):
    from quantranker import data

    fake = pd.DataFrame(
        {"ticker": ["AAPL", "GOOGL", "GOOG", "FOXA", "FOX", "NWSA", "NWS", "BRK.B", "V", "MSFT"], "sector": ["IT"] * 10}
    )
    monkeypatch.setattr(data, "_fetch_sp500", lambda: fake.copy())
    got = data.load_universe("sp500_dedup")["ticker"].tolist()
    assert got == ["AAPL", "GOOGL", "FOXA", "NWSA", "MSFT"]  # BRK-B and V have no buildable market value
    plain = data.load_universe("sp500")["ticker"].tolist()
    assert "GOOG" in plain and "V" in plain and "BRK-B" in plain  # the plain spec is unchanged


def test_the_exclusion_list_is_only_for_data_availability_and_has_the_declared_size():
    """Written from the gate output of 2026-12-19 (names with no market value on over 10% of earning days)."""
    from quantranker.data import NO_MARKET_VALUE

    assert len(NO_MARKET_VALUE) == 21 and {"V", "BRK-B", "STZ", "KKR", "NSC"} <= NO_MARKET_VALUE
    assert not NO_MARKET_VALUE & {"AAPL", "MSFT", "GOOGL", "JPM", "XOM"}


def test_composite_is_left_out_of_a_placebo_run():
    """It uses no labels, so it would keep its real IC in a table whose point is that every IC collapses."""
    cfg = Config()
    cfg.cv.n_splits, cfg.cv.min_train_days = 3, 400
    cfg.features.fundamentals = True
    md = _fake_fundamentals(synthetic_market(n_tickers=40, n_days=1100, seed=2))
    res = run_pipeline(md, cfg, log=lambda _: None, lean=True, placebo=True)
    assert COMPOSITE not in res.metrics["signals"]
