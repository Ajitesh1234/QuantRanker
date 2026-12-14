"""Point-in-time feature engineering.

Every feature at date ``t`` is a function of prices/volumes up to and including the close of
``t``. Nothing here ever looks forward; ``tests/test_no_lookahead.py`` enforces that by
recomputing on truncated data and demanding identical values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureConfig

FEATURE_NAMES = [
    "mom_12_1",
    "mom_6_1",
    "rev_1m",
    "rev_1w",
    "vol_20",
    "vol_60",
    "vol_120",
    "vol_ratio",
    "beta_120",
    "idio_vol_120",
    "dist_52w_high",
    "ma_50_200",
    "rsi_14",
    "skew_60",
    "max_ret_21",
    "dollar_vol_60",
]
# opt-in via FeatureConfig.residual_momentum
EXTRA_FEATURES = ["resmom_12_1", "resmom_6_1"]


def residual_momentum(ret: pd.DataFrame, mkt: pd.Series, beta: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Momentum of market-adjusted returns, scaled by their own volatility (Blitz et al. style).

    Daily residual = return - beta * market return, using the beta known at the *previous*
    close. The most recent 21 days are skipped, and the sum is divided by the window's
    standard deviation so quiet, steady winners outrank volatile ones.
    """
    resid = ret - beta.clip(-0.5, 3.0).shift(1).mul(mkt, axis=0)
    skipped = resid.shift(21)
    out: dict[str, pd.DataFrame] = {}
    for name, window in (("resmom_12_1", 231), ("resmom_6_1", 105)):
        roll = skipped.rolling(window, min_periods=window)
        out[name] = roll.sum() / roll.std()
    return out


def raw_features(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute raw (un-normalised) features as wide date x ticker frames."""
    ret = close.pct_change(fill_method=None)
    mkt = ret.mean(axis=1)  # equal-weight universe return on the same day
    f: dict[str, pd.DataFrame] = {}

    f["mom_12_1"] = close.shift(21) / close.shift(252) - 1.0  # skips the latest month
    f["mom_6_1"] = close.shift(21) / close.shift(126) - 1.0
    f["rev_1m"] = close / close.shift(21) - 1.0
    f["rev_1w"] = close / close.shift(5) - 1.0

    for w in (20, 60, 120):
        f[f"vol_{w}"] = ret.rolling(w, min_periods=w).std()
    f["vol_ratio"] = f["vol_20"] / f["vol_120"]

    var_m = mkt.rolling(120, min_periods=120).var()
    beta = ret.rolling(120, min_periods=120).cov(mkt).div(var_m, axis=0)
    f["beta_120"] = beta
    f.update(residual_momentum(ret, mkt, beta))
    idio_var = f["vol_120"] ** 2 - beta**2 * var_m.to_numpy()[:, None]
    f["idio_vol_120"] = np.sqrt(idio_var.clip(lower=0.0))

    f["dist_52w_high"] = close / close.rolling(252, min_periods=252).max() - 1.0
    f["ma_50_200"] = (
        close.rolling(50, min_periods=50).mean() / close.rolling(200, min_periods=200).mean() - 1.0
    )

    delta = close.diff()
    up = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-delta).clip(lower=0.0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["rsi_14"] = 100.0 * up / (up + dn)

    f["skew_60"] = ret.rolling(60, min_periods=60).skew()
    f["max_ret_21"] = ret.rolling(21, min_periods=21).max()
    dvol = (close * volume).rolling(60, min_periods=60).mean()
    f["dollar_vol_60"] = np.log(dvol.where(dvol > 0))

    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def sector_demean(wide: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    """Subtract, on every date, the mean of each name's sector."""
    keys = sectors.reindex(wide.columns).to_numpy()
    return wide - wide.T.groupby(keys).transform("mean").T


def to_long(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack aligned wide frames into one long frame indexed by (date, ticker)."""
    first = next(iter(frames.values()))
    idx = pd.MultiIndex.from_product([first.index, first.columns], names=["date", "ticker"])
    data = {
        k: v.reindex(index=first.index, columns=first.columns).to_numpy(dtype=float).ravel()
        for k, v in frames.items()
    }
    return pd.DataFrame(data, index=idx)


def cross_sectional(
    raw: dict[str, pd.DataFrame], names: list[str], sectors: pd.Series, cfg: FeatureConfig
) -> pd.DataFrame:
    """Rank-transform every feature within each date (optionally after sector-demeaning).

    Output columns are named ``<feature>_cs`` and live in [-0.5, 0.5]. Ranking per date makes
    the model immune to market-wide level shifts and regime-dependent feature scales.
    """
    out: dict[str, pd.DataFrame] = {}
    for name in names:
        x = raw[name]
        if cfg.sector_neutral:
            x = sector_demean(x, sectors)
        r = x.rank(axis=1, pct=True) - 0.5
        too_few = x.notna().sum(axis=1) < cfg.min_names_per_date
        r.loc[too_few, :] = np.nan
        out[f"{name}_cs"] = r
    return to_long(out)
