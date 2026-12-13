"""Signal-quality and performance statistics, with honest uncertainty."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------------------
# Information coefficient
# --------------------------------------------------------------------------------------
def daily_rank_ic(score: pd.Series, target: pd.Series, min_names: int = 10) -> pd.Series:
    """Spearman correlation between score and target, one value per date (vectorised)."""
    df = pd.concat({"s": score, "y": target}, axis=1).dropna()
    g = df.groupby(level=0)
    rs, ry = g["s"].rank(), g["y"].rank()
    rs = rs - rs.groupby(level=0).transform("mean")
    ry = ry - ry.groupby(level=0).transform("mean")
    num = (rs * ry).groupby(level=0).sum()
    den = np.sqrt((rs**2).groupby(level=0).sum() * (ry**2).groupby(level=0).sum())
    ic = (num / den.where(den > 0)).rename("ic")
    return ic[g.size() >= min_names]


def block_bootstrap_indices(n: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Moving-block bootstrap indices, shape (n_boot, n). Blocks keep serial correlation."""
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)
    return idx[:, :n]


def block_bootstrap_ci(
    x: np.ndarray, block: int, stat=np.mean, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 5:
        return float("nan"), float("nan")
    samples = x[block_bootstrap_indices(len(x), block, n_boot, seed)]
    stats = np.apply_along_axis(stat, 1, samples)
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def ic_summary(ic: pd.Series, horizon: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean IC with the corrections that matter for overlapping forward returns.

    Daily ICs of a ``horizon``-day target are serially correlated (consecutive days share
    ``horizon - 1`` days of returns), so a naive t-stat is inflated by roughly ``sqrt(horizon)``.
    We report (a) a t-stat on a non-overlapping subsample and (b) a block-bootstrap 95% CI
    whose block length is ``3 * horizon``: persistent signals (momentum, volatility) keep IC
    autocorrelated well beyond the label overlap, and a longer block is the conservative choice.
    """
    ic = ic.dropna()
    if len(ic) < 10:
        return {k: float("nan") for k in ("mean", "std", "icir", "t_stat", "ci_lo", "ci_hi", "hit_rate")} | {
            "n_days": len(ic)
        }
    sub = ic.iloc[::horizon]
    t_stat = float(sub.mean() / (sub.std(ddof=1) / math.sqrt(len(sub)))) if len(sub) > 2 else float("nan")
    lo, hi = block_bootstrap_ci(ic.to_numpy(), 3 * horizon, n_boot=n_boot, seed=seed)
    return {
        "mean": float(ic.mean()),
        "std": float(ic.std(ddof=1)),
        "icir": float(ic.mean() / ic.std(ddof=1)),
        "t_stat": t_stat,
        "ci_lo": lo,
        "ci_hi": hi,
        "hit_rate": float((ic > 0).mean()),
        "n_days": int(len(ic)),
    }


# --------------------------------------------------------------------------------------
# Deciles
# --------------------------------------------------------------------------------------
def decile_returns(score: pd.Series, target: pd.Series, n: int = 10) -> pd.Series:
    """Average target per score-bin (1 = lowest score) after averaging within each date."""
    df = pd.concat({"s": score, "y": target}, axis=1).dropna()
    pct = df.groupby(level=0)["s"].rank(method="first", pct=True)
    df["bin"] = np.clip(np.ceil(pct * n) - 1, 0, n - 1).astype(int) + 1
    per_date = df.groupby([df.index.get_level_values(0), "bin"])["y"].mean()
    return per_date.groupby(level=1).mean().rename("mean_target")


def monotonicity(decile_means: pd.Series) -> float:
    """Spearman correlation between decile index and decile mean (1 = perfectly monotone)."""
    return float(decile_means.rank().corr(pd.Series(range(len(decile_means)), index=decile_means.index).rank()))


# --------------------------------------------------------------------------------------
# Portfolio statistics
# --------------------------------------------------------------------------------------
def performance_stats(r: pd.Series, periods_per_year: float) -> dict:
    r = r.dropna()
    n = len(r)
    if n < 3:
        return {}
    eq = (1 + r).cumprod()
    # drawdown is measured from the *starting* equity of 1.0, so a first-period loss counts
    curve = pd.concat([pd.Series([1.0]), eq.reset_index(drop=True)], ignore_index=True)
    years = n / periods_per_year
    cagr = float(eq.iloc[-1] ** (1 / years) - 1) if eq.iloc[-1] > 0 else float("nan")
    sd = float(r.std(ddof=1))
    mdd = float((curve / curve.cummax() - 1).min())
    return {
        "total_return": float(eq.iloc[-1] - 1),
        "cagr": cagr,
        "ann_vol": sd * math.sqrt(periods_per_year),
        "sharpe": float(r.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
        "hit_rate": float((r > 0).mean()),
        "n_periods": int(n),
    }


def sharpe_ci(r: pd.Series, periods_per_year: float, block: int = 2, n_boot: int = 2000, seed: int = 0):
    def _sharpe(x: np.ndarray) -> float:
        sd = x.std(ddof=1)
        return float(x.mean() / sd * math.sqrt(periods_per_year)) if sd > 0 else float("nan")

    return block_bootstrap_ci(r.to_numpy(), block, stat=_sharpe, n_boot=n_boot, seed=seed)


def alpha_beta(r: pd.Series, m: pd.Series, periods_per_year: float) -> dict:
    """OLS of strategy returns on market returns: r = a + b*m + e (plain, not HAC, errors)."""
    df = pd.concat({"r": r, "m": m}, axis=1).dropna()
    n = len(df)
    if n < 10:
        return {}
    X = np.column_stack([np.ones(n), df["m"].to_numpy()])
    y = df["r"].to_numpy()
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (n - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {
        "alpha_ann": float(coef[0] * periods_per_year),
        "alpha_t": float(coef[0] / se[0]),
        "beta": float(coef[1]),
        "beta_t": float(coef[1] / se[1]),
        "r2": float(1 - resid @ resid / ss_tot) if ss_tot > 0 else float("nan"),
    }
