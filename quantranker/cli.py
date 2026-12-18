"""Command line interface:  python -m quantranker <command>"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import Config


def _cfg(args: argparse.Namespace) -> Config:
    return Config.from_yaml(args.config)


def cmd_run(args: argparse.Namespace) -> int:
    from .data import fetch_market_data
    from .pipeline import run_pipeline, save_results
    from .report import make_figures, render_summary, update_readme

    cfg = _cfg(args)
    print(f"[run] downloading/loading prices for universe '{cfg.data.universe}' ...")
    md = fetch_market_data(cfg.data, refresh=args.refresh, fundamentals=cfg.features.fundamentals)
    print(f"[run] {len(md.tickers)} tickers, {md.close.index[0].date()} -> {md.close.index[-1].date()}")
    res = run_pipeline(md, cfg, placebo=args.placebo)
    out = save_results(res, args.out)
    make_figures(res, out)
    print("\n" + render_summary(res.metrics) + f"\n\nSaved to {out}/")
    if args.update_readme:
        update_readme(args.readme, out / "metrics.json", out.as_posix())
        print(f"[run] README results block updated: {args.readme}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the whole pipeline on a synthetic market (no internet, ~20 s)."""
    from .data import synthetic_market
    from .pipeline import run_pipeline, save_results
    from .report import make_figures, render_summary

    cfg = _cfg(args)
    cfg.cv.n_splits, cfg.cv.min_train_days = 4, 600
    md = synthetic_market(n_tickers=60, n_days=1800, signal=args.signal, seed=args.seed)
    res = run_pipeline(md, cfg)
    out = save_results(res, args.out)
    make_figures(res, out)
    print("\n[SYNTHETIC DATA: validates the machinery, says nothing about real markets]\n")
    print(render_summary(res.metrics) + f"\n\nSaved to {out}/")
    return 0


def cmd_signals(args: argparse.Namespace) -> int:
    from .data import fetch_market_data
    from .signals import latest_signals, save_signals

    cfg = _cfg(args)
    md = fetch_market_data(cfg.data, refresh=args.refresh, fundamentals=cfg.features.fundamentals)
    df = latest_signals(md, cfg)
    path = save_signals(df, args.out)
    if df.attrs.get("age_days", 0) > 5:
        print(f"[warn] latest signal date is {df.attrs['age_days']} days old: run with --refresh")
    print(df[df["side"] != ""].groupby("side").head(5).to_string(index=False))
    print(f"\nSaved {len(df)} rows to {path}")
    return 0


def cmd_alert(args: argparse.Namespace) -> int:
    import pandas as pd

    from .alerts import format_message, send_telegram

    df = pd.read_csv(args.signals)
    text = format_message(df)
    print(text)
    if not args.dry_run:
        send_telegram(text)
        print("\n[alert] sent.")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import update_readme

    update_readme(args.readme, Path(args.results) / "metrics.json", Path(args.results).as_posix())
    print(f"Updated {args.readme}")
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from .data import fetch_market_data, synthetic_market
    from .study import render_study, run_study, update_study_readme

    if args.readme_only:  # re-render the README block from a finished study; runs nothing
        update_study_readme(args.readme, Path(args.out) / "study.json", Path(args.out).as_posix())
        print(f"[study] README study block updated from {args.out}/study.json")
        return 0
    cfg = _cfg(args)
    if args.synthetic:
        cfg.cv.n_splits, cfg.cv.min_train_days, cfg.model.n_estimators = 3, 500, 30
        dev = synthetic_market(n_tickers=40, n_days=1400, signal=2.0, seed=1)
        hold = synthetic_market(n_tickers=40, n_days=1400, signal=2.0, seed=2)
    else:
        if cfg.data.universe != "bundled":
            raise SystemExit("study needs data.universe: bundled (the holdout is the rest of the S&P 500)")
        dev = fetch_market_data(cfg.data, refresh=args.refresh)
        hold = None
        if not args.no_holdout:
            hcfg = replace(cfg.data, universe="sp500_holdout", cache_dir=f"{cfg.data.cache_dir}/holdout")
            print("[study] downloading the holdout universe (S&P 500 minus the bundled names) ...")
            hold = fetch_market_data(hcfg, refresh=args.refresh)
            print(f"[study] holdout: {len(hold.tickers)} tickers")
    study = run_study(dev, hold, cfg, args.out, force_holdout=args.rerun_holdout)
    print("\n" + render_study(study) + f"\n\nSaved to {args.out}/")
    if args.update_readme:
        update_study_readme(args.readme, Path(args.out) / "study.json", Path(args.out).as_posix())
        print(f"[study] README study block updated: {args.readme}")
    return 0


def cmd_stress(args: argparse.Namespace) -> int:
    from .data import fetch_market_data, synthetic_market
    from .pipeline import run_pipeline
    from .stress import render_stress, run_stress, update_stress_readme

    cfg = _cfg(args)
    if args.synthetic:
        cfg.cv.n_splits, cfg.cv.min_train_days, cfg.model.n_estimators = 3, 500, 30
        md = synthetic_market(n_tickers=40, n_days=1600, signal=2.0, seed=1)
    else:
        md = fetch_market_data(cfg.data, refresh=args.refresh, fundamentals=cfg.features.fundamentals)
    res = run_pipeline(md, cfg, log=print, lean=True)
    result = run_stress(res, md, cfg.labels.horizon, args.out)
    print("\n" + render_stress(result) + f"\n\nSaved to {args.out}/")
    if args.update_readme:
        update_stress_readme(args.readme, Path(args.out) / "stress.json", Path(args.out).as_posix())
        print(f"[stress] README stress block updated: {args.readme}")
    return 0


def cmd_paper(args: argparse.Namespace) -> int:
    from .data import fetch_market_data, load_universe
    from .paper import run_paper

    cfg = _cfg(args)
    md = fetch_market_data(cfg.data, refresh=args.refresh, fundamentals=cfg.features.fundamentals)
    s = run_paper(md, cfg, args.out, expected_tickers=len(load_universe(cfg.data.universe)))
    print(f"[paper] added {s['rows_added_today']} ledger rows; {s['n_settled']} books settled")
    if s["skipped"]:
        print(f"[paper] today's ranking was NOT recorded: {s['skipped']}")
    print(Path(args.out, "SUMMARY.md").read_text(encoding="utf-8"))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from .validation import run_validation

    table, _ = run_validation(args.out, seed=args.seed)
    print("\n" + table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quantranker", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", default="config.yaml", help="path to config.yaml")

    sp = sub.add_parser("run", help="download data, run purged walk-forward, write results/")
    common(sp)
    sp.add_argument("--out", default="results")
    sp.add_argument("--refresh", action="store_true", help="ignore the price cache")
    sp.add_argument("--placebo", action="store_true", help="shuffle training labels: IC must collapse to ~0")
    sp.add_argument("--update-readme", action="store_true")
    sp.add_argument("--readme", default="README.md")
    sp.set_defaults(fn=cmd_run)

    sp = sub.add_parser("demo", help="full pipeline on a synthetic market, offline")
    common(sp)
    sp.add_argument("--out", default="results_demo")
    sp.add_argument("--signal", type=float, default=3.0)
    sp.add_argument("--seed", type=int, default=1)
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("signals", help="score the latest date with a model fit on all history")
    common(sp)
    sp.add_argument("--out", default="data/latest_signals.csv")
    sp.add_argument("--refresh", action="store_true")
    sp.set_defaults(fn=cmd_signals)

    sp = sub.add_parser("alert", help="send the latest signals to Telegram")
    sp.add_argument("--signals", default="data/latest_signals.csv")
    sp.add_argument("--dry-run", action="store_true", help="print the message, do not send")
    sp.set_defaults(fn=cmd_alert)

    sp = sub.add_parser("report", help="refresh the README results block from results/metrics.json")
    sp.add_argument("--results", default="results")
    sp.add_argument("--readme", default="README.md")
    sp.set_defaults(fn=cmd_report)

    sp = sub.add_parser("study", help="pre-planned 8-trial study with a one-shot holdout confirmation")
    common(sp)
    sp.add_argument("--out", default="study")
    sp.add_argument("--refresh", action="store_true")
    sp.add_argument("--no-holdout", action="store_true", help="development trials only")
    sp.add_argument("--rerun-holdout", action="store_true", help="allow a second holdout run (it is one-shot)")
    sp.add_argument("--readme-only", action="store_true", help="only refresh the README block from <out>/study.json")
    sp.add_argument("--synthetic", action="store_true", help="offline smoke test on synthetic markets")
    sp.add_argument("--update-readme", action="store_true")
    sp.add_argument("--readme", default="README.md")
    sp.set_defaults(fn=cmd_study)

    sp = sub.add_parser("stress", help="re-read the out-of-sample run through crisis episodes and regimes")
    common(sp)
    sp.add_argument("--out", default="stress")
    sp.add_argument("--refresh", action="store_true")
    sp.add_argument("--synthetic", action="store_true", help="offline smoke test on a synthetic market")
    sp.add_argument("--update-readme", action="store_true")
    sp.add_argument("--readme", default="README.md")
    sp.set_defaults(fn=cmd_stress)

    sp = sub.add_parser("paper", help="record today's ranking in the live ledger and settle books that are due")
    common(sp)
    sp.add_argument("--out", default="paper")
    sp.add_argument("--refresh", action="store_true", help="re-download prices (always use this in automation)")
    sp.set_defaults(fn=cmd_paper)

    sp = sub.add_parser("fundamentals", help="download SEC EDGAR fundamentals and print coverage / sanity checks")
    common(sp)
    sp.add_argument("--refresh", action="store_true", help="re-download prices and filings")
    sp.add_argument("--ic", action="store_true", help="also print a descriptive single-factor IC table")
    sp.add_argument("--horizon", type=int, default=21)
    sp.set_defaults(fn=cmd_fundamentals)

    sp = sub.add_parser("validate", help="run the pipeline on synthetic worlds with a known answer")
    sp.add_argument("--out", default=None)
    sp.add_argument("--seed", type=int, default=1)
    sp.set_defaults(fn=cmd_validate)
    return p


def cmd_fundamentals(args: argparse.Namespace) -> int:
    """Download SEC fundamentals for the configured universe and print the checks to read before trusting them."""
    from .data import fetch_market_data
    from .edgar import coverage_report, factor_ic_table, history_gaps, mcap_gaps, spot_check

    cfg = _cfg(args)
    if args.refresh:  # force a fresh pull of prices and every filing, once
        from .edgar import attach_fundamentals

        md = attach_fundamentals(
            fetch_market_data(cfg.data, refresh=True), cfg.data.cache_dir, refresh=True, refresh_facts=True
        )
    else:
        md = fetch_market_data(cfg.data, fundamentals=True)
    print(f"[fundamentals] {len(md.tickers)} tickers, {md.close.index[0].date()} -> {md.close.index[-1].date()}\n")
    print(coverage_report(md) + "\n")
    print(spot_check(md) + "\n")
    gaps = history_gaps(md)
    print("Tickers whose earnings history starts 3+ years after their prices (check these):")
    print("  " + ("\n  ".join(gaps) if gaps else "none") + "\n")
    mg = mcap_gaps(md)
    print("Tickers with earnings but no market value for over 10% of those days (check these):")
    print("  " + ("\n  ".join(mg) if mg else "none") + "\n")
    if args.ic:
        t = factor_ic_table(md, horizon=args.horizon)
        print(f"Single-factor sector-neutral IC, {args.horizon}-day horizon (descriptive; nine features looked at):")
        print(t.to_string(float_format=lambda x: f"{x:+.4f}"))
    return 0


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    sys.exit(args.fn(args))
