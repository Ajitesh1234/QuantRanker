"""Self-validation: does the pipeline behave correctly in worlds where we know the truth?

Three synthetic markets are generated (a strong up-drift, beta correlated with volatility, fat
tails), and the *entire* pipeline is run on each:

1. ``no signal``       returns are unpredictable      -> must find IC ~ 0 and no alpha
2. ``planted signal``  a weak, slow drift exists      -> must recover a positive, significant IC
3. ``placebo``         same market, training labels   -> must find IC ~ 0 again; if it did not,
                       shuffled inside every date        the evaluation harness itself would be
                                                         leaking test information (scoring,
                                                         alignment). Look-ahead *inside features*
                                                         is caught by tests/test_no_lookahead.py.

Passing these does not prove a strategy works. Failing them proves it is broken.
"""

from __future__ import annotations

from pathlib import Path

from .config import Config
from .data import synthetic_market
from .pipeline import MODEL_NAME, RunResult, run_pipeline
from .report import make_figures


def _cfg() -> Config:
    cfg = Config()
    cfg.cv.n_splits, cfg.cv.min_train_days = 4, 600
    return cfg


def run_validation(out_dir: str | Path | None = None, seed: int = 1, log=print) -> tuple[str, dict[str, RunResult]]:
    worlds = [
        ("No predictable signal", 0.0, False),
        ("Planted weak signal", 3.0, False),
        ("Planted signal + shuffled training labels (placebo)", 3.0, True),
    ]
    results: dict[str, RunResult] = {}
    rows = []
    for title, signal, placebo in worlds:
        log(f"[validate] {title}")
        md = synthetic_market(n_tickers=60, n_days=1800, signal=signal, seed=seed)
        res = run_pipeline(md, _cfg(), placebo=placebo, log=lambda _: None)
        results[title] = res
        s = res.metrics["signals"][MODEL_NAME]["ic_raw"]
        b = res.metrics["backtest"][MODEL_NAME]
        rows.append(
            f"| {title} | {s['mean']:.4f} | [{s['ci_lo']:.3f}, {s['ci_hi']:.3f}] | {s['t_stat']:.2f} | "
            f"{b['sharpe']:.2f} | {b['vs_universe']['alpha_t']:.2f} | {b['vs_universe']['beta']:.2f} |"
        )
    table = "\n".join(
        [
            "| Synthetic world | Mean IC | 95% CI | t-stat | Net Sharpe | Alpha t-stat | Beta to market |",
            "| :-- | --: | :--: | --: | --: | --: | --: |",
            *rows,
        ]
    )
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "validation.md").write_text(table + "\n", encoding="utf-8")
        make_figures(results["Planted weak signal"], out)
    return table, results
