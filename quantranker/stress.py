"""How does the strategy behave when markets are at their worst?

The average Sharpe of a backtest hides what matters to someone who would risk money: the days
everything breaks. This module re-reads a finished run through three lenses:

* **Named episodes** (COVID crash, 2022 bear, 2018 Q4, the April 2025 tariff shock, ...). The list is
  fixed in this file *before* any result is looked at, and every episode is reported, good or bad.
* **Tail periods:** the strategy's return in the market's worst and best 10% of holding periods.
* **Volatility regimes:** calm, normal and stressed markets, by trailing 60-day realised volatility.

Every number comes from out-of-sample scores: each period was scored by a model trained only on
earlier data. Resolution is one rebalance period (10 trading days by default), so very short
shocks are smeared across the period that contains them. A period is assigned to an episode by its
*signal* date; the holding window then runs lag + horizon days beyond it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import MarketData  # noqa: E402
from .pipeline import MODEL_NAME, RunResult  # noqa: E402
from .report import COLORS, LABELS, _num, _pct, _style, replace_block  # noqa: E402

STRESS_START, STRESS_END = "<!-- STRESS:START -->", "<!-- STRESS:END -->"


@dataclass(frozen=True)
class Episode:
    name: str
    start: str
    end: str
    note: str


EPISODES: tuple[Episode, ...] = (
    Episode("China devaluation sell-off", "2015-08-17", "2015-10-02", "Aug 2015 flash crash, VIX above 40"),
    Episode("Oil / China sell-off", "2016-01-04", "2016-02-11", "S&P 500 about -10% in six weeks"),
    Episode("Volmageddon", "2018-01-26", "2018-04-02", "Short-vol products collapse, correction"),
    Episode("Q4 2018 sell-off", "2018-10-01", "2018-12-24", "Rate fears, about -19% peak to trough"),
    Episode("COVID crash", "2020-02-19", "2020-03-23", "Fastest 30% fall on record"),
    Episode("COVID rebound", "2020-03-24", "2020-06-08", "Violent junk-led rally"),
    Episode("Vaccine rotation", "2020-11-02", "2021-02-26", "Value and junk rally, momentum crash"),
    Episode("2022 bear market", "2022-01-03", "2022-10-12", "Inflation and rate shock"),
    Episode("Bank crisis", "2023-03-08", "2023-04-28", "SVB and Credit Suisse"),
    Episode("Tariff shock", "2025-04-02", "2025-05-30", "April 2025 tariff sell-off and rebound"),
)

VOL_BUCKETS = ((0.0, 0.15, "Calm (vol < 15%)"), (0.15, 0.25, "Normal (15-25%)"), (0.25, 9.9, "Stressed (vol > 25%)"))


def _compound(r: pd.Series) -> float:
    return float((1 + r.dropna()).prod() - 1) if len(r.dropna()) else float("nan")


def _max_dd(r: pd.Series) -> float:
    """Worst peak-to-trough fall of the compounded curve, measured from a starting equity of 1.0."""
    r = r.dropna()
    if r.empty:
        return float("nan")
    eq = (1 + r).cumprod()
    peak = np.maximum(eq.cummax(), 1.0)
    return float((eq / peak - 1).min())


def episode_table(
    periods: pd.DataFrame, ic: pd.Series | None = None, episodes: Sequence[Episode] = EPISODES, min_periods: int = 2
) -> pd.DataFrame:
    """One row per episode that holds at least ``min_periods`` rebalance periods."""
    rows = []
    for ep in episodes:
        sel = periods[(periods.index >= pd.Timestamp(ep.start)) & (periods.index <= pd.Timestamp(ep.end))]
        if len(sel) < min_periods:
            continue
        ic_ep = (
            ic[(ic.index >= pd.Timestamp(ep.start)) & (ic.index <= pd.Timestamp(ep.end))].mean()
            if ic is not None
            else float("nan")
        )
        rows.append(
            {
                "episode": ep.name,
                "start": ep.start,
                "end": ep.end,
                "note": ep.note,
                "n_periods": len(sel),
                "strategy": _compound(sel["net"]),
                "market": _compound(sel["market"]),
                "worst_period": float(sel["net"].min()),
                "max_drawdown": _max_dd(sel["net"]),
                "hit_rate": float((sel["net"] > 0).mean()),
                "ic": float(ic_ep),
            }
        )
    return pd.DataFrame(rows)


def tail_table(periods: pd.DataFrame, tail: float = 0.10) -> pd.DataFrame:
    """Strategy return when the market's holding-period return was in its worst / best ``tail``."""
    p = periods.dropna(subset=["net", "market"])
    if len(p) < 20:
        return pd.DataFrame()
    lo, hi = p["market"].quantile(tail), p["market"].quantile(1 - tail)
    groups = {
        f"Market's worst {tail:.0%} of periods": p[p["market"] <= lo],
        "Market down (all)": p[p["market"] < 0],
        "Market up (all)": p[p["market"] >= 0],
        f"Market's best {tail:.0%} of periods": p[p["market"] >= hi],
        "All periods": p,
    }
    rows = [
        {
            "group": k,
            "n_periods": len(v),
            "market": float(v["market"].mean()),
            "strategy": float(v["net"].mean()),
            "hit_rate": float((v["net"] > 0).mean()),
            "worst_period": float(v["net"].min()),
        }
        for k, v in groups.items()
    ]
    return pd.DataFrame(rows)


def realized_vol(close: pd.DataFrame, window: int = 60) -> pd.Series:
    """Trailing annualised volatility of the equal-weight universe, known at each close."""
    mkt = close.pct_change(fill_method=None).mean(axis=1)
    return mkt.rolling(window, min_periods=window).std() * math.sqrt(252)


def vol_regime_table(periods: pd.DataFrame, vol: pd.Series, periods_per_year: float) -> pd.DataFrame:
    p = periods.dropna(subset=["net"]).copy()
    p["vol"] = vol.reindex(p.index, method="ffill")
    rows = []
    for lo, hi, label in VOL_BUCKETS:
        s = p[(p["vol"] >= lo) & (p["vol"] < hi)]
        if len(s) < 2:
            continue
        sd = s["net"].std(ddof=1)
        sharpe = float(s["net"].mean() / sd * math.sqrt(periods_per_year)) if len(s) >= 8 and sd > 0 else float("nan")
        rows.append(
            {
                "regime": label,
                "n_periods": len(s),
                "market": float(s["market"].mean()),
                "strategy": float(s["net"].mean()),
                "sharpe": sharpe,
                "hit_rate": float((s["net"] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def run_stress(
    res: RunResult, md: MarketData, horizon: int, out_dir: str | Path, episodes: Sequence[Episode] = EPISODES
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ppy = 252 / horizon
    vol = realized_vol(md.close)
    result: dict = {"horizon_days": horizon, "signals": {}}
    for name, bt in res.backtests.items():
        if bt.periods.empty:
            continue
        ic = res.ic_series.get(name)
        result["signals"][name] = {
            "episodes": episode_table(bt.periods, ic, episodes).to_dict("records"),
            "tails": tail_table(bt.periods).to_dict("records"),
            "regimes": vol_regime_table(bt.periods, vol, ppy).to_dict("records"),
        }
    main = result["signals"].get(MODEL_NAME, {}).get("episodes", [])
    result["skipped_episodes"] = [e.name for e in episodes if e.name not in {r["episode"] for r in main}]
    (out / "stress.json").write_text(json.dumps(result, indent=2, default=float))
    (out / "stress.md").write_text(render_stress(result) + "\n", encoding="utf-8")
    if MODEL_NAME in res.backtests and not res.backtests[MODEL_NAME].periods.empty:
        plot_stress(res, result, out / "stress.png", episodes)
    return result


def plot_stress(res: RunResult, result: dict, path: Path, episodes: Sequence[Episode] = EPISODES) -> None:
    _style()
    per = res.backtests[MODEL_NAME].periods
    rows = result["signals"].get(MODEL_NAME, {}).get("episodes", [])
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 8.2), gridspec_kw={"height_ratios": [1.1, 1]})
    eq = (1 + per["net"].fillna(0)).cumprod()
    mk = (1 + per["market"].fillna(0)).cumprod()
    a.plot(eq.index, eq, color=COLORS["lambdarank"], lw=1.6, label="LambdaRank long-short (net)")
    a.plot(mk.index, mk, color=COLORS["universe"], lw=1.1, alpha=0.8, label="Equal-weight universe")
    present = {r["episode"] for r in rows}
    for ep in episodes:
        if ep.name in present:
            a.axvspan(pd.Timestamp(ep.start), pd.Timestamp(ep.end), color="#EF4444", alpha=0.12, lw=0)
    a.set_yscale("log")
    a.set_title("Equity curve with stress episodes shaded")
    a.legend(loc="upper left")
    if rows:
        y = np.arange(len(rows))
        strat, uni = [r["strategy"] * 100 for r in rows], [r["market"] * 100 for r in rows]
        b.barh(y + 0.18, strat, 0.34, color=COLORS["lambdarank"], label="Strategy (net)")
        b.barh(y - 0.18, uni, 0.34, color=COLORS["universe"], label="Equal-weight universe")
        b.set_yticks(y)
        b.set_yticklabels([r["episode"] for r in rows])
        b.invert_yaxis()
        b.axvline(0, color="black", lw=0.8)
        b.set_xlabel("Compounded return over the episode (%)")
        b.legend(loc="lower right")
    b.set_title("Return in each episode")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
def render_stress(result: dict) -> str:
    h = result["horizon_days"]
    lines = [
        f"_Scores are out-of-sample (each period was scored by a model trained on earlier data only), though the "
        f"design choices were made knowing this history. Resolution is one {h}-day rebalance period, so a shock "
        "shorter than that is averaged into its period. A period belongs to an episode by its signal date; its "
        "holding window then runs about two weeks past the date shown, so the first and last days of an episode are "
        "only partly covered. Episodes hold few periods, so read each row as an anecdote, not a statistic. IC is the "
        "mean of the daily rank IC inside the window, so it samples more dates than the return columns. The episode "
        "list was fixed in code before any result was seen; episodes the out-of-sample window does not cover are "
        "listed, not hidden._"
    ]
    for name in (MODEL_NAME, *[k for k in result["signals"] if k != MODEL_NAME]):
        sig = result["signals"].get(name)
        if not sig:
            continue
        label = LABELS.get(name, name)
        lines += ["", f"**{label}: named episodes**", ""]
        if sig["episodes"]:
            lines += [
                "| Episode | Window | Periods | Strategy | Universe | Worst period | Max DD | Hit rate | IC |",
                "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |",
            ]
            for r in sig["episodes"]:
                lines.append(
                    f"| {r['episode']} | {r['start']} to {r['end']} | {r['n_periods']} | {_pct(r['strategy'])} | "
                    f"{_pct(r['market'])} | {_pct(r['worst_period'])} | {_pct(r['max_drawdown'])} | "
                    f"{_pct(r['hit_rate'], 0)} | {_num(r['ic'], 3)} |"
                )
        else:
            lines.append("_No named episode falls inside the out-of-sample window._")
        if name != MODEL_NAME:
            continue
        if sig["tails"]:
            lines += [
                "",
                f"**{label}: by market direction**",
                "",
                "| Market condition | Periods | Mean universe return | Mean strategy return | Hit rate | "
                "Worst period |",
                "| :-- | --: | --: | --: | --: | --: |",
            ]
            for r in sig["tails"]:
                lines.append(
                    f"| {r['group']} | {r['n_periods']} | {_pct(r['market'], 2)} | {_pct(r['strategy'], 2)} | "
                    f"{_pct(r['hit_rate'], 0)} | {_pct(r['worst_period'])} |"
                )
        if sig["regimes"]:
            lines += [
                "",
                f"**{label}: by volatility regime** (trailing 60-day realised volatility of the universe)",
                "",
                "| Regime | Periods | Mean universe return | Mean strategy return | Sharpe | Hit rate |",
                "| :-- | --: | --: | --: | --: | --: |",
            ]
            for r in sig["regimes"]:
                lines.append(
                    f"| {r['regime']} | {r['n_periods']} | {_pct(r['market'], 2)} | {_pct(r['strategy'], 2)} | "
                    f"{_num(r['sharpe'])} | {_pct(r['hit_rate'], 0)} |"
                )
    if result.get("skipped_episodes"):
        lines += ["", "_Not covered by the out-of-sample window (fewer than 2 periods): "
                  + ", ".join(result["skipped_episodes"]) + "._"]
    if any(result["signals"].get(MODEL_NAME, {}).get("regimes", [])):
        lines += ["", "_Volatility-regime Sharpes rest on few, clustered periods (the stressed bucket is dominated by "
                  "a handful of episodes), so treat them as rough._"]
    return "\n".join(lines)


def update_stress_readme(readme: str | Path, stress_json: str | Path, rel_dir: str = "stress") -> None:
    result = json.loads(Path(stress_json).read_text())
    body = render_stress(result) + f"\n\n![Stress episodes]({rel_dir}/stress.png)"
    replace_block(readme, STRESS_START, STRESS_END, body)
