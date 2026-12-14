"""A pre-planned study, run once, reported in full.

Version 1 of the research showed no tradable edge: a tiny signal (IC about 0.015 against the
neutral target, gross Sharpe about 0.2) that costs of trading consumed. This module tests, under
rules fixed *before* any result was seen, whether three plausible fixes change that:

* a 21-day horizon instead of 10 (about half the trades);
* a rank buffer (hysteresis), so names only switch sides on a meaningful rank change;
* residual (beta-adjusted) momentum features.

That is 2 x 2 x 2 = 8 trials. The protocol:

1. All 8 are run on the *development* universe (the bundled large caps).
   Every trial is scored on the *same* out-of-sample dates (the intersection of what each could produce),
   because features with longer warm-up (residual momentum) would otherwise start later and be judged on a
   different stretch of market history.
2. One is selected by a rule declared in advance (``SELECTION_RULE``).
3. The selected configuration (and, as a control, the default) is run **once** on the *holdout*
   universe: S&P 500 names that were never used in development. The selection is written to disk first and a
   second holdout run is refused unless explicitly forced.
4. Every trial is reported, with the number of trials and the Sharpe a best-of-N pick would reach
   by luck alone (``expected_max_sharpe``).
5. A pass/fail verdict follows a rule also declared in advance (``VERDICT_RULE``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import Config
from .data import MarketData
from .labels import build_panel
from .pipeline import MODEL_NAME, oos_span, run_pipeline, save_results
from .report import STUDY_END, STUDY_START, _num, _pct, make_figures, replace_block

EULER_GAMMA = 0.5772156649015329
SELECTION_RULE = "highest median net Sharpe across all rebalance phases (LambdaRank long-short, after costs)"
VERDICT_RULE = "holdout net alpha t-stat >= 2.0 AND median net Sharpe across rebalance phases > 0"


@dataclass(frozen=True)
class Trial:
    horizon: int
    rank_buffer: float
    residual_momentum: bool

    @property
    def name(self) -> str:
        feat = "resmom" if self.residual_momentum else "base"
        return f"h{self.horizon}-buf{round(self.rank_buffer * 100)}-{feat}"

    @property
    def complexity(self) -> int:
        return int(self.horizon != 10) + int(self.rank_buffer > 0) + int(self.residual_momentum)


def default_grid() -> list[Trial]:
    """The 8 pre-declared trials. The first is the default configuration."""
    return [Trial(h, b, r) for r in (False, True) for b in (0.0, 0.10) for h in (10, 21)]


def trial_config(base: Config, trial: Trial) -> Config:
    cfg = Config.from_dict(base.to_dict())
    cfg.labels.horizon = trial.horizon
    cfg.backtest.rank_buffer = trial.rank_buffer
    cfg.features.residual_momentum = trial.residual_momentum
    return cfg


def common_window(md: MarketData, cfgs: Sequence[Config]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Latest start and earliest end of the out-of-sample periods the configurations would produce."""
    spans = [oos_span(build_panel(md, c.features, c.labels), c) for c in cfgs]
    start, end = max(s[0] for s in spans), min(s[1] for s in spans)
    if start >= end:
        raise ValueError("the configurations share no out-of-sample dates; use more history or fewer splits")
    return start, end


def sharpe_standard_error(sharpe: float, n_days: int) -> float:
    """Approximate standard error of an annualised Sharpe estimated from ``n_days`` of returns (iid)."""
    years = n_days / 252
    return float(math.sqrt((1 + 0.5 * sharpe**2) / years)) if years > 0 and np.isfinite(sharpe) else float("nan")


def summarize(metrics: dict) -> dict:
    """The handful of numbers the study compares, pulled from a pipeline run."""
    s, b, ps = metrics["signals"][MODEL_NAME], metrics["backtest"][MODEL_NAME], metrics["phase_sharpe"]
    va = b.get("vs_universe", {})
    nan = float("nan")
    return {
        "ic_raw": s["ic_raw"]["mean"],
        "ic_raw_t": s["ic_raw"]["t_stat"],
        "ic_neutral": s["ic_neutral"]["mean"],
        "ic_neutral_t": s["ic_neutral"]["t_stat"],
        "gross_sharpe": b.get("gross_sharpe", nan),
        "net_sharpe": b.get("sharpe", nan),
        "phase_median": ps["median"],
        "phase_min": ps["min"],
        "phase_max": ps["max"],
        "alpha_ann": va.get("alpha_ann", nan),
        "alpha_t": va.get("alpha_t", nan),
        "beta": va.get("beta", nan),
        "turnover": b.get("avg_turnover", nan),
        "cagr": b.get("cagr", nan),
        "max_drawdown": b.get("max_drawdown", nan),
        "n_oos_days": metrics["meta"]["n_oos_days"],
    }


def expected_max_sharpe(sharpes: Sequence[float]) -> float:
    """Sharpe the best of N zero-skill trials is expected to show by luck (Bailey & Lopez de Prado).

    Uses the cross-trial dispersion of Sharpe ratios. Approximate: trials on the same data are
    correlated, which makes real dispersion (and so this threshold) smaller than for independent
    trials, so treat it as a rough yardstick rather than a p-value.
    """
    x = np.asarray([s for s in sharpes if np.isfinite(s)], float)
    n = len(x)
    if n < 2:
        return 0.0
    z = (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * math.e))
    return float(x.std(ddof=1) * z)


def select_trial(rows: Sequence[dict]) -> int:
    """Index of the winner under ``SELECTION_RULE``; ties go to the simpler configuration."""

    def key(i: int) -> tuple:
        v = rows[i]["phase_median"]
        v = -math.inf if v is None or not np.isfinite(v) else v
        return (-v, rows[i]["complexity"], i)

    return min(range(len(rows)), key=key)


def run_study(
    dev: MarketData,
    holdout: MarketData | None,
    base: Config,
    out_dir: str | Path,
    grid: Sequence[Trial] | None = None,
    log: Callable[[str], None] = print,
    force_holdout: bool = False,
) -> dict:
    grid = list(grid or default_grid())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if holdout is not None and (out / "holdout" / "metrics.json").exists() and not force_holdout:
        raise RuntimeError(
            f"{out}/holdout already holds a completed holdout run. The holdout is one-shot by design: "
            "re-running it after seeing the result would turn it into another tuning set. "
            "Delete the folder (or pass --rerun-holdout) only if you accept that."
        )

    cfgs = [trial_config(base, t) for t in grid]
    window = common_window(dev, cfgs)
    log(f"[study] all development trials are scored on {window[0].date()} .. {window[1].date()}")

    rows: list[dict] = []
    for i, (trial, cfg) in enumerate(zip(grid, cfgs, strict=True), 1):
        log(f"[study] development trial {i}/{len(grid)}: {trial.name}")
        res = run_pipeline(dev, cfg, log=lambda _: None, lean=True, oos_window=window)
        row = {"trial": trial.name, **asdict(trial), "complexity": trial.complexity, **summarize(res.metrics)}
        rows.append(row)
        log(
            f"         IC(neutral) {row['ic_neutral']:+.4f}  gross Sharpe {row['gross_sharpe']:+.2f}  "
            f"net Sharpe {row['net_sharpe']:+.2f}  phase median {row['phase_median']:+.2f}"
        )

    if not any(np.isfinite(r["phase_median"]) for r in rows):
        raise RuntimeError("no development trial produced a finite Sharpe; nothing to select")
    best = select_trial(rows)
    sr0 = expected_max_sharpe([r["phase_median"] for r in rows])
    sel = rows[best]
    study: dict = {
        "n_trials": len(rows),
        "selection_rule": SELECTION_RULE,
        "verdict_rule": VERDICT_RULE,
        "dev_window": [str(window[0].date()), str(window[1].date())],
        "trials": rows,
        "selected": sel["trial"],
        "expected_max_sharpe_by_luck": sr0,
        "sharpe_standard_error": sharpe_standard_error(sel["phase_median"], sel["n_oos_days"]),
        "selected_clears_luck_threshold": bool(sel["phase_median"] > sr0),
        "holdout": None,
    }
    _write(study, rows, out)  # the selection is on disk BEFORE the holdout is touched

    if holdout is not None:
        winner, control = grid[best], grid[0]
        hold_cfgs = [trial_config(base, winner)] + ([trial_config(base, control)] if control != winner else [])
        hwin = common_window(holdout, hold_cfgs)
        log(f"[study] one-shot holdout run with the selected configuration: {winner.name}")
        res = run_pipeline(holdout, hold_cfgs[0], log=log, oos_window=hwin)
        save_results(res, out / "holdout")
        make_figures(res, out / "holdout")
        summary = summarize(res.metrics)
        study["holdout"] = {
            "trial": winner.name,
            "n_tickers": res.metrics["meta"]["n_tickers"],
            "oos_start": res.metrics["meta"]["oos_start"],
            "oos_end": res.metrics["meta"]["oos_end"],
            "summary": summary,
            "confirmed": bool(summary["alpha_t"] >= 2.0 and summary["phase_median"] > 0),
            "control": None,
        }
        if control != winner:
            log(f"[study] control: default configuration on the same holdout ({control.name})")
            ctl = run_pipeline(holdout, hold_cfgs[1], log=lambda _: None, lean=True, oos_window=hwin)
            study["holdout"]["control"] = {"trial": control.name, "summary": summarize(ctl.metrics)}
        _write(study, rows, out)
    return study


def _write(study: dict, rows: list[dict], out: Path) -> None:
    pd.DataFrame(rows).to_csv(out / "study.csv", index=False)
    (out / "study.json").write_text(json.dumps(study, indent=2, default=float))
    (out / "study.md").write_text(render_study(study) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------
def render_study(study: dict) -> str:
    n = study["n_trials"]
    lines = [
        f"_{n} configurations were declared in advance and all {n} are shown, scored on the same dates "
        f"({study['dev_window'][0]} to {study['dev_window'][1]}). Selection rule: "
        f"{study['selection_rule']}. The dispersion below is the price of looking {n} times._",
        "",
        "**Development universe** (bundled large caps)",
        "",
        "| Trial | Horizon | Buffer | Resid. mom. | IC raw (t) | IC neutral (t) | Gross Sharpe | Net Sharpe | "
        "Net Sharpe, phases min / median / max | Alpha t | Turnover |",
        "| :-- | --: | --: | :-: | --: | --: | --: | --: | :--: | --: | --: |",
    ]
    for r in study["trials"]:
        mark = " **(selected)**" if r["trial"] == study["selected"] else ""
        lines.append(
            f"| {r['trial']}{mark} | {r['horizon']}d | {_pct(r['rank_buffer'], 0)} | "
            f"{'yes' if r['residual_momentum'] else 'no'} | {_num(r['ic_raw'], 4)} ({_num(r['ic_raw_t'], 1)}) | "
            f"{_num(r['ic_neutral'], 4)} ({_num(r['ic_neutral_t'], 1)}) | {_num(r['gross_sharpe'])} | "
            f"{_num(r['net_sharpe'])} | {_num(r['phase_min'])} / {_num(r['phase_median'])} / "
            f"{_num(r['phase_max'])} | {_num(r['alpha_t'], 1)} | {_pct(r['turnover'], 0)} |"
        )
    sel = next(r for r in study["trials"] if r["trial"] == study["selected"])
    clears = "does" if study["selected_clears_luck_threshold"] else "does **not**"
    lines += [
        "",
        f"Rough yardstick for luck: with {n} trials the best is expected to reach a Sharpe of about "
        f"**{_num(study['expected_max_sharpe_by_luck'])}** by chance (Bailey and Lopez de Prado), and the selected "
        f"trial's median Sharpe is {_num(sel['phase_median'])}, so it {clears} clear that bar. Treat the bar as "
        f"generous to the model: the trials share data and models (the buffer changes only the portfolio, "
        f"not the signal), so their spread understates luck. The standard error of a Sharpe over this window is "
        f"about **{_num(study.get('sharpe_standard_error', float('nan')))}**, which is the more honest scale "
        "for what differences mean.",
    ]
    h = study.get("holdout")
    if h:
        s = h["summary"]
        lines += [
            "",
            f"**One-shot confirmation** on {h['n_tickers']} S&P 500 stocks never used in development "
            f"({h['oos_start']} to {h['oos_end']}), run once with the selected configuration.",
            "",
            "| Configuration | IC raw (t) | IC neutral (t) | Gross Sharpe | Net Sharpe, phases median "
            "| Alpha (ann., t) | Beta | Turnover |",
            "| :-- | --: | --: | --: | --: | :--: | --: | --: |",
        ]
        runs = [(f"{h['trial']} (selected)", s)]
        if h.get("control"):
            runs.append((f"{h['control']['trial']} (default, control)", h["control"]["summary"]))
        for label, x in runs:
            lines.append(
                f"| {label} | {_num(x['ic_raw'], 4)} ({_num(x['ic_raw_t'], 1)}) | "
                f"{_num(x['ic_neutral'], 4)} ({_num(x['ic_neutral_t'], 1)}) | {_num(x['gross_sharpe'])} | "
                f"{_num(x['phase_median'])} | {_pct(x['alpha_ann'])} ({_num(x['alpha_t'], 1)}) | "
                f"{_num(x['beta'])} | {_pct(x['turnover'], 0)} |"
            )
        verdict = "CONFIRMED" if h["confirmed"] else "NOT CONFIRMED"
        lines += [
            "",
            f"**Verdict: {verdict}.** Criterion fixed in advance: {study['verdict_rule']}.",
            "",
            "_Caveats: the holdout stocks are today's S&P 500 members, so survivorship bias can flatter results "
            "there too; "
            "it covers the same calendar period as development, so market-wide regimes are shared; "
            "the alpha t-stat is plain OLS from the first rebalance phase (the Sharpe criterion uses all phases)._",
        ]
    return "\n".join(lines)


def update_study_readme(readme: str | Path, study_json: str | Path, rel_dir: str = "study") -> None:
    study = json.loads(Path(study_json).read_text())
    body = render_study(study)
    if study.get("holdout"):
        body += f"\n\n![Holdout equity curve]({rel_dir}/holdout/equity.png)"
    replace_block(readme, STUDY_START, STUDY_END, body)
