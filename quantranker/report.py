"""Figures and Markdown tables generated from a finished run (nothing is hand-typed)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .pipeline import COMPOSITE, MODEL_NAME, RunResult  # noqa: E402

COLORS = {
    "lambdarank": "#4F46E5",
    "lgbm_regression": "#0EA5E9",
    "ridge": "#10B981",
    "momentum_12_1": "#F59E0B",
    "reversal_1m": "#94A3B8",
    COMPOSITE: "#DB2777",
    "universe": "#475569",
    "index": "#94A3B8",
}
LABELS = {
    "lambdarank": "LightGBM LambdaRank",
    "lgbm_regression": "LightGBM regression",
    "ridge": "Ridge (linear)",
    "momentum_12_1": "12-1M momentum",
    "reversal_1m": "1M reversal",
    COMPOSITE: "Factor composite (fixed weights)",
}
README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
STUDY_START, STUDY_END = "<!-- STUDY:START -->", "<!-- STUDY:END -->"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )


def _equity(r: pd.Series) -> pd.Series:
    eq = (1 + r.fillna(0)).cumprod()
    return pd.concat([pd.Series([1.0], index=[eq.index[0] - pd.Timedelta(days=1)]), eq])


def plot_equity(res: RunResult, path: Path) -> None:
    _style()
    p = res.backtests[MODEL_NAME].periods
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, height_ratios=[3, 1])
    series = [
        ("Long-short LambdaRank (net of costs)", _equity(p["net"]), COLORS[MODEL_NAME], 2.2, "-"),
        (
            "Long-short momentum baseline (net)",
            _equity(res.backtests["momentum_12_1"].periods["net"]),
            COLORS["momentum_12_1"],
            1.4,
            "-",
        ),
        ("Equal-weight universe", _equity(p["market"]), COLORS["universe"], 1.4, "--"),
    ]
    if p["benchmark"].notna().sum() > 10:
        series.append(("Benchmark index", _equity(p["benchmark"]), COLORS["index"], 1.2, ":"))
    for label, eq, color, lw, ls in series:
        ax.plot(eq.index, eq.values, label=label, color=color, lw=lw, ls=ls)
    ax.set_ylabel("Growth of $1")
    ax.set_title("Out-of-sample equity curve (10-day rebalance, beta-neutral long-short)")
    ax.legend(loc="upper left")
    dd = _equity(p["net"])
    dd = dd / dd.cummax() - 1
    ax2.fill_between(dd.index, dd.values * 100, 0, color=COLORS[MODEL_NAME], alpha=0.35)
    ax2.set_ylabel("Drawdown %")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_ic(res: RunResult, path: Path) -> None:
    _style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    for name, ic in res.ic_series.items():
        if name not in (MODEL_NAME, "momentum_12_1", "ridge"):
            continue
        c = ic.fillna(0).cumsum()
        ax.plot(c.index, c.values, label=LABELS[name], color=COLORS[name], lw=2.2 if name == MODEL_NAME else 1.4)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Cumulative daily rank IC (out-of-sample)")
    ax.set_ylabel("Cumulative IC")
    ax.legend(loc="upper left")

    names = list(res.metrics["signals"])
    means = [res.metrics["signals"][n]["ic_raw"]["mean"] for n in names]
    lo = [res.metrics["signals"][n]["ic_raw"]["ci_lo"] for n in names]
    hi = [res.metrics["signals"][n]["ic_raw"]["ci_hi"] for n in names]
    y = np.arange(len(names))
    ax2.barh(y, means, color=[COLORS[n] for n in names], alpha=0.9)
    err = [np.array(means) - np.array(lo), np.array(hi) - np.array(means)]
    ax2.errorbar(means, y, xerr=err, fmt="none", ecolor="k", capsize=3, lw=1)
    ax2.axvline(0, color="k", lw=0.8)
    ax2.set_yticks(y, [LABELS[n] for n in names])
    ax2.invert_yaxis()
    ax2.set_title("Mean IC with 95% block-bootstrap CI")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_deciles(res: RunResult, path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(1, 11)
    w = 0.38
    for i, name in enumerate((MODEL_NAME, "momentum_12_1")):
        vals = res.metrics["signals"][name]["decile_excess_bps"]
        ax.bar(x + (i - 0.5) * w, vals, w, label=LABELS[name], color=COLORS[name])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xlabel("Score decile (1 = lowest, 10 = highest)")
    ax.set_ylabel("10-day return vs universe (bps)")
    ax.set_title("Average forward return by predicted decile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(res: RunResult, path: Path, top: int = 16) -> None:
    _style()
    imp = res.importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh([n.removesuffix("_cs") for n in imp.index], imp.values * 100, color=COLORS[MODEL_NAME])
    ax.set_xlabel("Share of total mean |SHAP| (%)")
    ax.set_title("What the model uses (averaged over folds)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_figures(res: RunResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"{k}.png" for k in ("equity", "ic", "deciles", "importance")}
    plot_equity(res, paths["equity"])
    plot_ic(res, paths["ic"])
    plot_deciles(res, paths["deciles"])
    plot_importance(res, paths["importance"])
    return paths


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------
def _pct(x: float, d: int = 1) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _num(x: float, d: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def render_summary(m: dict) -> str:
    meta = m["meta"]
    lines = [
        f"_Out-of-sample {meta['oos_start']} to {meta['oos_end']} · {meta['n_tickers']} tickers · "
        f"{meta['n_folds']} purged walk-forward folds · {meta['horizon_days']}-day horizon._",
        "",
        "**Signal quality** (daily Spearman rank IC against the raw forward return; t-stat uses "
        "non-overlapping samples; CI is a 3x-horizon block bootstrap; the decile spread is "
        "market-relative, not beta-adjusted: the alpha column below is the beta-adjusted evidence)",
        "",
        "| Signal | Mean IC | 95% CI | t-stat | ICIR | Top-bottom decile (bps) | Monotonicity |",
        "| :-- | --: | :--: | --: | --: | --: | --: |",
    ]
    for name, s in m["signals"].items():
        ic = s["ic_raw"]
        lines.append(
            f"| {LABELS[name]} | {_num(ic['mean'], 4)} | [{_num(ic['ci_lo'], 4)}, {_num(ic['ci_hi'], 4)}] | "
            f"{_num(ic['t_stat'])} | {_num(ic['icir'], 3)} | {_num(s['decile_spread_bps'], 0)} | "
            f"{_num(s['monotonicity'])} |"
        )
    lines += [
        "",
        "**Strategy** (beta-neutral long-short, top/bottom decile, net of 10 bps trading cost "
        "and 50 bps/yr borrow)",
        "",
        "| Strategy | CAGR | Vol | Sharpe [95% CI] | Max DD | Turnover/rebal | Beta | Alpha (ann., t) |",
        "| :-- | --: | --: | :--: | --: | --: | --: | :--: |",
    ]
    for name, b in m["backtest"].items():
        if not b:
            continue
        va = b.get("vs_universe", {})
        lines.append(
            f"| {LABELS[name]} | {_pct(b['cagr'])} | {_pct(b['ann_vol'])} | "
            f"{_num(b['sharpe'])} [{_num(b['sharpe_ci_lo'], 1)}, {_num(b['sharpe_ci_hi'], 1)}] | "
            f"{_pct(b['max_drawdown'])} | {_pct(b['avg_turnover'], 0)} | {_num(va.get('beta'))} | "
            f"{_pct(va.get('alpha_ann'))} ({_num(va.get('alpha_t'), 1)}) |"
        )
    benchmarks = (
        ("benchmark_equal_weight", "Equal-weight universe (long only)"),
        ("benchmark_index", "Benchmark index (long only)"),
    )
    for key, label in benchmarks:
        b = m.get(key)
        if b:
            lines.append(
                f"| {label} | {_pct(b['cagr'])} | {_pct(b['ann_vol'])} | {_num(b['sharpe'])} | "
                f"{_pct(b['max_drawdown'])} | - | 1.00 | - |"
            )
    ps = m.get("phase_sharpe")
    if ps:
        lines += [
            "",
            f"_Sharpe of the LambdaRank book across all {len(ps['all'])} possible rebalance phases: "
            f"min {_num(ps['min'])} / median {_num(ps['median'])} / max {_num(ps['max'])}. "
            "A result that depends on the phase is noise._",
        ]
    pc = m.get("phase_sharpe_composite")
    if pc:
        lines += [
            "",
            f"_The fixed-weight factor composite across the same {len(pc['all'])} phases: "
            f"min {_num(pc['min'])} / median {_num(pc['median'])} / max {_num(pc['max'])}._",
        ]
    lines += [
        "",
        "> **Read this with the caveats below.** Universe = today's large caps (survivorship bias), "
        "only 10 bps of linear costs, no market impact. Treat absolute numbers as optimistic; "
        "the comparison between rows (same data, same costs) is what carries information.",
    ]
    return "\n".join(lines)


def replace_block(readme: str | Path, start: str, end: str, body: str) -> None:
    """Replace everything between two marker comments (markers kept) with ``body``."""
    readme = Path(readme)
    text = readme.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise ValueError(f"{readme} has no {start} ... {end} block")
    block = f"{start}\n{body}\n{end}"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    readme.write_text(pattern.sub(lambda _: block, text), encoding="utf-8")


def update_readme(readme: str | Path, metrics_path: str | Path, figures_dir_rel: str = "results") -> None:
    readme = Path(readme)
    text = readme.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        raise ValueError(f"{readme} has no {README_START} ... {README_END} block")
    m = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    block = (
        f"{README_START}\n{render_summary(m)}\n\n"
        f"![Equity curve]({figures_dir_rel}/equity.png)\n\n"
        f"![Information coefficient]({figures_dir_rel}/ic.png)\n\n"
        f"<p align=\"center\"><img src=\"{figures_dir_rel}/deciles.png\" width=\"48%\"> "
        f"<img src=\"{figures_dir_rel}/importance.png\" width=\"48%\"></p>\n"
        f"{README_END}"
    )
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    readme.write_text(pattern.sub(lambda _: block, text), encoding="utf-8")
