"""Targets and the model-ready panel.

Timing convention (the single most common place for ML-for-finance bugs):

* the signal is formed with data up to the close of day ``t``;
* the trade happens at the close of ``t + lag`` (default 1 day later, never the same bar);
* the position is held for ``horizon`` days and exits at the close of ``t + lag + horizon``.

So the label for date ``t`` is ``close[t+lag+horizon] / close[t+lag] - 1`` and the backtest
earns exactly that same number. Training labels therefore *end* at ``t + lag + horizon``,
which is why the walk-forward splitter purges ``lag + horizon`` days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FeatureConfig, LabelConfig
from .data import MarketData
from .edgar import FUND_FEATURES, fundamental_raw
from .features import EXTRA_FEATURES, FEATURE_NAMES, cross_sectional, raw_features, sector_demean, to_long


def forward_returns(close: pd.DataFrame, horizon: int, lag: int) -> pd.DataFrame:
    """Return earned from the close of t+lag to the close of t+lag+horizon."""
    return close.shift(-(lag + horizon)) / close.shift(-lag) - 1.0


def make_targets(fwd: pd.DataFrame, beta: pd.DataFrame, sectors: pd.Series, cfg: LabelConfig) -> pd.DataFrame:
    """Build the ranking targets from forward returns.

    ``fwd_resid`` removes the part of each stock's return explained by the market (using its
    *trailing, point-in-time* beta) and, optionally, its sector. Ranking residuals instead of
    raw returns stops the model from being paid for simply owning high-beta stocks in a bull
    market, which is exactly the failure mode of the first version of this project.
    """
    mkt = fwd.mean(axis=1)
    if cfg.beta_neutral:
        resid = fwd - beta.clip(-0.5, 3.0).mul(mkt, axis=0)
    else:
        resid = fwd.sub(mkt, axis=0)
    if cfg.sector_neutral:
        resid = sector_demean(resid, sectors)
    pct = resid.rank(axis=1, pct=True)
    grade = np.ceil(pct * cfg.n_grades) - 1.0  # 0 .. n_grades-1, higher is better
    return to_long(
        {
            "fwd_ret": fwd,
            "fwd_excess": fwd.sub(mkt, axis=0),
            "fwd_resid": resid,
            "target_pct": pct - 0.5,
            "grade": grade,
        }
    )


@dataclass
class Panel:
    """Everything the models and backtest need, aligned on (date, ticker)."""

    X: pd.DataFrame  # features (*_cs), complete rows only
    y: pd.DataFrame  # fwd_ret, fwd_excess, fwd_resid, target_pct, grade (NaN when unlabeled)
    aux: pd.DataFrame  # beta, vol (raw, point-in-time) for portfolio construction
    baselines: pd.DataFrame  # mom_12_1_cs, rev_1m_cs: always built, even if excluded as features
    fwd: pd.DataFrame  # wide forward returns
    beta: pd.DataFrame  # wide trailing beta
    vol: pd.DataFrame  # wide trailing 60d vol
    sectors: pd.Series

    @property
    def labeled(self) -> pd.Series:
        return self.y["grade"].notna()


def build_panel(md: MarketData, fcfg: FeatureConfig, lcfg: LabelConfig) -> Panel:
    raw = raw_features(md.close, md.volume)
    names = [n for n in FEATURE_NAMES if n not in fcfg.exclude]
    if fcfg.residual_momentum:
        names += [n for n in EXTRA_FEATURES if n not in fcfg.exclude]
    fund_cols: list[str] = []
    if fcfg.fundamentals:
        if md.fundamentals is None:
            raise ValueError(
                "features.fundamentals is on but no fundamentals are attached; "
                "load data with fetch_market_data(..., fundamentals=True)"
            )
        raw.update(fundamental_raw(md.fundamentals))
        fnames = [n for n in FUND_FEATURES if n not in fcfg.exclude]
        names += fnames
        fund_cols = [f"{n}_cs" for n in fnames]
    X = cross_sectional(raw, names, md.sectors, fcfg)
    if fund_cols:  # no filing yet (or a bank with no gross profit) is a neutral rank, not a dropped row
        X[fund_cols] = X[fund_cols].fillna(0.0)
    X = X.dropna()
    fwd = forward_returns(md.close, lcfg.horizon, lcfg.lag)
    y = make_targets(fwd, raw["beta_120"], md.sectors, lcfg).reindex(X.index)
    aux = to_long({"beta": raw["beta_120"], "vol": raw["vol_60"]}).reindex(X.index)
    baselines = cross_sectional(raw, ["mom_12_1", "rev_1m"], md.sectors, fcfg).reindex(X.index)
    return Panel(X, y, aux, baselines, fwd, raw["beta_120"], raw["vol_60"], md.sectors)
