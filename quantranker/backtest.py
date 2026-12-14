"""Sector- and beta-neutral long/short backtest (approximately dollar-neutral) with costs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .metrics import alpha_beta, performance_stats, sharpe_ci


def _choose(best_first: list[str], k: int, k_hold: int, held: set[str]) -> list[str]:
    """Pick ``k`` names, preferring incumbents that are still inside the wider ``k_hold`` zone."""
    keepers = [t for t in best_first[:k_hold] if t in held][:k]
    keep_set = set(keepers)
    fillers = [t for t in best_first if t not in keep_set][: k - len(keepers)]
    return keepers + fillers


def select_weights(
    score: pd.Series,
    sectors: pd.Series,
    beta: pd.Series,
    vol: pd.Series,
    cfg: BacktestConfig,
    prev: pd.Series | None = None,
) -> pd.Series:
    """Portfolio weights for one date. Longs are positive, shorts negative.

    * picks the top/bottom ``quantile`` of names (inside each sector if ``sector_neutral``);
    * with ``rank_buffer > 0`` and previous weights ``prev``, a name already held stays in the
      book while it remains inside the top/bottom ``quantile + rank_buffer``; vacated slots are
      filled by the best-ranked newcomers, so every side keeps exactly the same name count and
      only the turnover changes;
    * equal or inverse-vol weights within each leg, each leg scaled to ``gross_per_side``;
    * if ``beta_neutral``, the leg with the larger beta exposure is scaled down so that
      ``sum(w * beta) == 0`` (scale never goes below 0.5 so the book cannot collapse).
    """
    score = score.dropna()
    if len(score) < 10:
        return pd.Series(dtype=float)
    q = cfg.quantile
    if cfg.rank_buffer < 0 or q + cfg.rank_buffer > 0.4:
        raise ValueError("need rank_buffer >= 0 and quantile + rank_buffer <= 0.4")
    held_long = set(prev[prev > 0].index) if prev is not None and len(prev) else set()
    held_short = set(prev[prev < 0].index) if prev is not None and len(prev) else set()
    longs: list[str] = []
    shorts: list[str] = []

    def pick(names: pd.Series) -> None:
        k = max(1, int(round(q * len(names))))
        k_hold = max(k, int(round((q + cfg.rank_buffer) * len(names))))
        ranked = list(names.sort_values(kind="mergesort").index)  # worst ... best
        shorts.extend(_choose(ranked, k, k_hold, held_short))
        longs.extend(_choose(ranked[::-1], k, k_hold, held_long))

    if cfg.sector_neutral:
        sec = sectors.reindex(score.index)
        for _, names in score.groupby(sec.to_numpy()):
            if len(names) >= 5:
                pick(names)
    else:
        pick(score)
    if not longs or not shorts:
        return pd.Series(dtype=float)

    def leg(names: list[str]) -> pd.Series:
        if cfg.weighting == "inv_vol":
            v = vol.reindex(names).astype(float)
            raw = 1.0 / v.where(v > 0).fillna(v.median())
        else:
            raw = pd.Series(1.0, index=names)
        return raw / raw.sum() * cfg.gross_per_side

    wl, ws = leg(longs), -leg(shorts)
    if cfg.beta_neutral:
        b = beta.reindex(score.index).astype(float)
        b = b.fillna(b.median() if b.notna().any() else 1.0)
        bl, bs = float((wl * b.reindex(wl.index)).sum()), float(-(ws * b.reindex(ws.index)).sum())
        if bl > 0 and bs > 0:
            if bl > bs:
                wl = wl * max(bs / bl, 0.5)
            else:
                ws = ws * max(bl / bs, 0.5)
    return pd.concat([wl, ws])


@dataclass
class BacktestResult:
    periods: pd.DataFrame  # one row per rebalance
    stats: dict


def run_backtest(
    scores: pd.Series,
    fwd: pd.DataFrame,
    sectors: pd.Series,
    beta: pd.DataFrame,
    vol: pd.DataFrame,
    cfg: BacktestConfig,
    horizon: int,
    benchmark_fwd: pd.Series | None = None,
    offset: int = 0,
) -> BacktestResult:
    """Rebalance every ``horizon`` days on out-of-sample ``scores`` (indexed by date, ticker).

    Because rebalances are ``horizon`` days apart and each position is held exactly
    ``horizon`` days, holding periods do not overlap and the period returns are the same
    numbers the model was trained to rank (``fwd``).

    ``offset`` (0..horizon-1) picks which of the ``horizon`` possible rebalance phases to
    trade; results should not hinge on that arbitrary choice, so the pipeline reports all of
    them. A held name whose forward return is missing (price history ends inside the holding
    period) is booked at 0% **and counted** in ``missing_return_positions``. That is *not* a
    delisting-return model: delistings are simply absent from a survivor-only universe.
    """
    dates = scores.index.get_level_values(0).unique().sort_values()[offset::horizon]
    rows = []
    prev = pd.Series(dtype=float)
    for d in dates:
        s = scores.xs(d, level=0)
        w = select_weights(s, sectors, beta.loc[d], vol.loc[d], cfg, prev)
        if w.empty or d not in fwd.index:
            continue
        r_raw = fwd.loc[d].reindex(w.index)
        r = r_raw.fillna(0.0)
        gross_ret = float((w * r).sum())
        names = w.index.union(prev.index)
        turnover = float(
            (w.reindex(names, fill_value=0.0) - prev.reindex(names, fill_value=0.0)).abs().sum()
        )
        short_gross = float(-w[w < 0].sum())
        cost = turnover * cfg.cost_bps / 1e4
        borrow = short_gross * cfg.borrow_bps_annual / 1e4 * horizon / 252
        b = beta.loc[d].reindex(w.index)
        has_bench = benchmark_fwd is not None and d in benchmark_fwd.index
        bench_ret = float(benchmark_fwd.loc[d]) if has_bench else np.nan
        rows.append(
            {
                "date": d,
                "gross": gross_ret,
                "cost": cost,
                "borrow": borrow,
                "net": gross_ret - cost - borrow,
                "long_ret": float((w[w > 0] * r[w > 0]).sum()),
                "short_ret": float((w[w < 0] * r[w < 0]).sum()),
                "turnover": turnover,
                "beta_exposure": float((w * b.fillna(b.median())).sum()),
                "net_exposure": float(w.sum()),
                "n_missing_ret": int(r_raw.isna().sum()),
                "n_long": int((w > 0).sum()),
                "n_short": int((w < 0).sum()),
                "market": float(fwd.loc[d].mean()),
                "benchmark": bench_ret,
            }
        )
        # drift weights to the end of the holding period; that is what we start from next time
        prev = w * (1 + r) / (1 + gross_ret)
    periods = pd.DataFrame(rows).set_index("date")
    if periods.empty:
        return BacktestResult(periods, {})
    ppy = 252 / horizon
    stats = performance_stats(periods["net"], ppy)
    stats["gross_sharpe"] = performance_stats(periods["gross"], ppy).get("sharpe", float("nan"))
    stats["sharpe_ci_lo"], stats["sharpe_ci_hi"] = sharpe_ci(periods["net"], ppy)
    stats["avg_turnover"] = float(periods["turnover"].mean())
    stats["avg_beta_exposure"] = float(periods["beta_exposure"].mean())
    stats["avg_net_exposure"] = float(periods["net_exposure"].mean())
    stats["missing_return_positions"] = int(periods["n_missing_ret"].sum())
    stats["vs_universe"] = alpha_beta(periods["net"], periods["market"], ppy)
    if periods["benchmark"].notna().sum() > 10:
        stats["vs_benchmark"] = alpha_beta(periods["net"], periods["benchmark"], ppy)
    return BacktestResult(periods, stats)
