"""Live signals: fit on everything labelled so far, score the most recent date."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest import select_weights
from .config import Config
from .data import MarketData
from .labels import build_panel
from .model import RankModel


def latest_signals(md: MarketData, cfg: Config) -> pd.DataFrame:
    """Rank the whole universe as of the last available close.

    Training uses only rows whose label window has fully closed (the last ``lag + horizon``
    dates have features but no label, so they are scored, never trained on).
    """
    panel = build_panel(md, cfg.features, cfg.labels)
    lab = panel.labeled
    model = RankModel(cfg.model, cfg.purge_days).fit(panel.X[lab], panel.y.loc[lab, "grade"])
    last = panel.X.index.get_level_values(0).max()
    X_last = panel.X.xs(last, level=0)
    score = pd.Series(model.predict(X_last), index=X_last.index, name="score")
    w = select_weights(score, panel.sectors, panel.beta.loc[last], panel.vol.loc[last], cfg.backtest)

    df = score.to_frame()
    df.insert(0, "date", last.date().isoformat())
    df.insert(1, "ticker", df.index)
    df["sector"] = panel.sectors.reindex(df.index).to_numpy()
    df["rank"] = df["score"].rank(ascending=False, method="first").astype(int)
    df["decile"] = (
        pd.qcut(df["score"].rank(method="first"), 10, labels=False).astype(int) + 1
    )  # 10 = best
    df["weight"] = w.reindex(df.index).fillna(0.0).to_numpy()
    df["side"] = df["weight"].map(lambda x: "LONG" if x > 0 else ("SHORT" if x < 0 else ""))
    df["beta"] = panel.beta.loc[last].reindex(df.index).to_numpy()
    df["vol_60d"] = panel.vol.loc[last].reindex(df.index).to_numpy()
    df.attrs["feature_lag_days"] = (md.close.index.max() - last).days  # features vs last price
    df.attrs["age_days"] = (pd.Timestamp.today().normalize() - last).days  # last price vs today
    return df.sort_values("rank").reset_index(drop=True)


def save_signals(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
