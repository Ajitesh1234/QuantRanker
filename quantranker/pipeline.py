"""End-to-end research pipeline: features -> purged walk-forward -> OOS scores -> metrics."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .backtest import BacktestResult, run_backtest
from .config import Config
from .cv import PurgedWalkForward
from .data import MarketData
from .labels import Panel, build_panel
from .metrics import daily_rank_ic, decile_returns, ic_summary, monotonicity, performance_stats
from .model import RankModel

MODEL_NAME = "lambdarank"
SIGNALS = [MODEL_NAME, "lgbm_regression", "ridge", "momentum_12_1", "reversal_1m"]


@dataclass
class RunResult:
    config: dict
    oos: pd.DataFrame  # (date, ticker) x [signals..., fwd_ret, fwd_excess, fwd_resid, fold]
    metrics: dict
    backtests: dict[str, BacktestResult]
    importance: pd.Series
    ic_series: dict[str, pd.Series] = field(default_factory=dict)
    decile_tables: dict[str, pd.Series] = field(default_factory=dict)


def _shuffle_within_date(y: pd.Series, seed: int) -> pd.Series:
    """Placebo: destroy the feature->label relationship but keep each date's label mix."""
    rng = np.random.default_rng(seed)
    out = y.copy()
    dates = y.index.get_level_values(0)
    for d in pd.unique(dates):
        m = np.asarray(dates == d)
        out.iloc[np.flatnonzero(m)] = rng.permutation(y.to_numpy()[m])
    return out


def walk_forward_scores(
    panel: Panel, cfg: Config, placebo: bool = False, log: Callable[[str], None] = print
) -> tuple[pd.DataFrame, pd.Series]:
    """Out-of-sample scores for every signal, plus mean |SHAP| averaged over folds."""
    labeled = panel.labeled
    X, y = panel.X[labeled], panel.y[labeled]
    dates = X.index.get_level_values(0)
    folds = PurgedWalkForward(cfg.cv.n_splits, cfg.cv.min_train_days, cfg.purge_days).split(
        dates.unique()
    )
    parts, importances = [], []
    for fold in folds:
        tr = np.asarray(dates.isin(fold.train_dates))
        te = np.asarray(dates.isin(fold.test_dates))
        Xtr, Xte = X[tr], X[te]
        grade, pct = y["grade"][tr], y["target_pct"][tr]
        if placebo:
            grade = _shuffle_within_date(grade, cfg.model.seed + fold.index)
            pct = _shuffle_within_date(pct, cfg.model.seed + fold.index)

        ranker = RankModel(cfg.model, cfg.purge_days, "lambdarank").fit(Xtr, grade)
        reg = RankModel(cfg.model, cfg.purge_days, "regression").fit(Xtr, pct)
        ridge = Ridge(alpha=10.0).fit(Xtr.to_numpy(float), pct.to_numpy(float))

        out = pd.DataFrame(index=Xte.index)
        out[MODEL_NAME] = ranker.predict(Xte)
        out["lgbm_regression"] = reg.predict(Xte)
        out["ridge"] = ridge.predict(Xte.to_numpy(float))
        out["momentum_12_1"] = panel.baselines.loc[Xte.index, "mom_12_1_cs"].to_numpy()
        out["reversal_1m"] = -panel.baselines.loc[Xte.index, "rev_1m_cs"].to_numpy()
        out = out.join(y.loc[Xte.index, ["fwd_ret", "fwd_excess", "fwd_resid"]])
        out["fold"] = fold.index
        parts.append(out)
        importances.append(ranker.mean_abs_shap(Xte))
        log(
            f"[fold {fold.index + 1}/{len(folds)}] train {fold.train_dates[0].date()}..{fold.train_dates[-1].date()}"
            f" ({ranker.n_trees} trees) -> test {fold.test_dates[0].date()}..{fold.test_dates[-1].date()}"
        )
    imp = pd.concat(importances, axis=1).mean(axis=1)
    return pd.concat(parts), (imp / imp.sum()).sort_values(ascending=False)


def evaluate(oos: pd.DataFrame, panel: Panel, cfg: Config, md: MarketData | None = None) -> tuple:
    """Compute IC, decile and backtest statistics for every signal."""
    h = cfg.labels.horizon
    signals: dict[str, dict] = {}
    ic_series: dict[str, pd.Series] = {}
    decile_tables: dict[str, pd.Series] = {}
    for name in SIGNALS:
        ic_raw = daily_rank_ic(oos[name], oos["fwd_ret"])
        ic_neu = daily_rank_ic(oos[name], oos["fwd_resid"])
        dec = decile_returns(oos[name], oos["fwd_excess"])
        ic_series[name], decile_tables[name] = ic_raw, dec
        signals[name] = {
            "ic_raw": ic_summary(ic_raw, h),
            "ic_neutral": ic_summary(ic_neu, h),
            "decile_excess_bps": [float(v * 1e4) for v in dec],
            "decile_spread_bps": float((dec.iloc[-1] - dec.iloc[0]) * 1e4),
            "monotonicity": monotonicity(dec),
        }

    bench_fwd = None
    if md is not None and md.benchmark is not None:
        b = md.benchmark
        bench_fwd = b.shift(-(cfg.labels.lag + h)) / b.shift(-cfg.labels.lag) - 1.0
    backtests: dict[str, BacktestResult] = {}
    for name in SIGNALS:
        backtests[name] = run_backtest(
            oos[name], panel.fwd, panel.sectors, panel.beta, panel.vol, cfg.backtest, h, bench_fwd
        )
    return signals, ic_series, decile_tables, backtests


def run_pipeline(
    md: MarketData, cfg: Config, placebo: bool = False, log: Callable[[str], None] = print
) -> RunResult:
    panel = build_panel(md, cfg.features, cfg.labels)
    log(
        f"[panel] {panel.X.index.get_level_values(1).nunique()} tickers, "
        f"{panel.X.index.get_level_values(0).nunique()} usable days, {panel.X.shape[1]} features"
    )
    oos, importance = walk_forward_scores(panel, cfg, placebo=placebo, log=log)
    signals, ic_series, decile_tables, backtests = evaluate(oos, panel, cfg, md)

    h = cfg.labels.horizon
    ppy = 252 / h
    mdl = backtests[MODEL_NAME]
    bench_fwd = None
    if md.benchmark is not None:
        b = md.benchmark
        bench_fwd = b.shift(-(cfg.labels.lag + h)) / b.shift(-cfg.labels.lag) - 1.0
    phase_sharpes = [
        run_backtest(
            oos[MODEL_NAME], panel.fwd, panel.sectors, panel.beta, panel.vol, cfg.backtest, h, bench_fwd, offset=k
        ).stats.get("sharpe", float("nan"))
        for k in range(h)
    ]
    uni_periods = mdl.periods["market"] if not mdl.periods.empty else pd.Series(dtype=float)
    metrics = {
        "meta": {
            "n_tickers": int(oos.index.get_level_values(1).nunique()),
            "oos_start": str(oos.index.get_level_values(0).min().date()),
            "oos_end": str(oos.index.get_level_values(0).max().date()),
            "n_oos_days": int(oos.index.get_level_values(0).nunique()),
            "n_folds": int(oos["fold"].nunique()),
            "horizon_days": h,
            "placebo": placebo,
            "survivorship_biased": True,
        },
        "signals": signals,
        "backtest": {k: v.stats for k, v in backtests.items()},
        "phase_sharpe": {
            "min": float(np.nanmin(phase_sharpes)),
            "median": float(np.nanmedian(phase_sharpes)),
            "max": float(np.nanmax(phase_sharpes)),
            "all": [float(x) for x in phase_sharpes],
        },
        "benchmark_equal_weight": performance_stats(uni_periods, ppy),
        "importance": {k: float(v) for k, v in importance.items()},
    }
    if md.benchmark is not None and not mdl.periods.empty:
        metrics["benchmark_index"] = performance_stats(mdl.periods["benchmark"], ppy)
    return RunResult(cfg.to_dict(), oos, metrics, backtests, importance, ic_series, decile_tables)


def save_results(res: RunResult, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res.metrics, indent=2, default=float))
    (out / "config_used.json").write_text(json.dumps(res.config, indent=2))
    res.backtests[MODEL_NAME].periods.to_csv(out / "backtest_periods.csv")
    try:
        res.oos.to_parquet(out / "oos_scores.parquet")
    except Exception:  # noqa: BLE001 - parquet engine is optional for this artefact
        res.oos.to_csv(out / "oos_scores.csv.gz")
    return out
