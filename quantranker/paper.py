"""A live, append-only paper-trading record.

Every trading day the model, trained only on data that existed that day, scores the universe and the
whole ranking is appended to ``ledger.csv``. Ten trading days after the (lagged) entry, the book is
settled against the prices that then exist and the result is appended to ``settled.csv``. Neither file
is ever rewritten: a settled book keeps the number it was settled with, even if a data vendor later
restates prices.

What this does and does not prove. The ranking for date ``t`` is written to the repository before its
outcome exists, and the git history and the GitHub Actions log show when. That is strong evidence the
signal was not fitted after the fact, but it is not cryptographic proof: commit timestamps are
self-reported and the code that defines the success criterion could be edited. The universe is the fixed
bundled list, so a stock that is delisted in future simply has no exit price (counted in ``n_missing``
and booked at 0%, which is disclosed in the summary, not hidden).

Accounting is deliberately conservative on the terms it models: each daily book is charged a full
entry **and** a full exit (``2 x gross x cost_bps``) plus borrow on the short side, as if no position were
ever rolled into the next book. It does not model spread, market impact or borrow beyond the flat rate.

Pre-declared success criterion: using the **first** ``MIN_BOOKS`` independent (non-overlapping) settled
books, which is about two years, the mean net return per book is positive with a t-stat of at least
``T_PASS``. The test is evaluated once, on exactly those books, so repeated peeking cannot inflate it.
It has low power: a real annual Sharpe of 0.5 passes only about one time in ten, so "not passing" means
"not shown", not "disproved".
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd

from .config import Config
from .data import MarketData

LEDGER_COLS = ["signal_date", "ticker", "sector", "score", "rank", "weight", "config_hash", "created_utc"]
SETTLED_COLS = [
    "signal_date",
    "pos",
    "entry_date",
    "exit_date",
    "gross",
    "net",
    "market",
    "ic",
    "n_long",
    "n_short",
    "n_missing",
    "config_hash",
    "lo_net",
    "lo_excess",
    "q_net",
]
# Variants declared on 2026-12-14, before the first book settled, and never changed afterwards. They are read
# off the same stored ranking, so they cost nothing extra and cannot be chosen after seeing results. They are
# informational: the success criterion below stays with the primary book alone (three variants means three
# looks, so any one of them "winning" would deserve suspicion).
#   lo_*: long-only, equal weight in the top 10% by score; "excess" is its return minus the equal-weight universe.
#   q_net: long the top 20%, short the bottom 20%, equal weight, +0.5 / -0.5 per side, no sector or beta scaling.
VARIANT_FRACTION = {"lo": 0.10, "q": 0.20}
MIN_BOOKS = 50
T_PASS = 2.0
MIN_COVERAGE = 0.95  # share of tickers that must have a price on the signal date
MARKET_CLOSE_UTC_MINUTES = 21 * 60 + 15  # 16:00 New York in winter is 21:00 UTC; plus a margin
_READ = {"dtype": {"signal_date": str, "ticker": str, "sector": str}, "keep_default_na": False, "na_values": [""]}


def config_hash(cfg: Config) -> str:
    d = cfg.to_dict()
    if d["model"].get("fixed_trees") == 0:  # an option added later is ignored at its default, so old hashes hold
        d["model"].pop("fixed_trees")
    if d["features"].get("fundamentals") is False:  # same rule for the fundamentals switch
        d["features"].pop("fundamentals")
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10]


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)


def _read_csv(path: Path, **kw) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path, **{**_READ, **kw})


def record_signals(signals: pd.DataFrame, ledger_path: str | Path, cfg: Config) -> int:
    """Append the day's full ranking. Never edits existing rows; a date already present is skipped.

    The append is atomic (write a temporary file, then rename), so a crash cannot leave a half-written
    book that later runs would mistake for a complete one. Returns the number of rows added.
    """
    path = Path(ledger_path)
    date = str(signals["date"].iloc[0])
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if existing.strip():
        seen = set(_read_csv(path, usecols=["signal_date"])["signal_date"])
        if date in seen:
            return 0
    new = pd.DataFrame(
        {
            "signal_date": date,
            "ticker": signals["ticker"].to_numpy(),
            "sector": signals["sector"].to_numpy(),
            "score": signals["score"].round(6).to_numpy(),
            "rank": signals["rank"].to_numpy(),
            "weight": signals["weight"].round(6).to_numpy(),
            "config_hash": config_hash(cfg),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )[LEDGER_COLS]
    path.parent.mkdir(parents=True, exist_ok=True)
    body = new.to_csv(index=False, header=not existing.strip(), lineterminator="\n")
    if existing and not existing.endswith("\n"):
        existing += "\n"
    _atomic_write(path, existing + body)
    return len(new)


def settle(ledger: pd.DataFrame, close: pd.DataFrame, cfg: Config, skip: set[str] | None = None) -> pd.DataFrame:
    """One row per signal date whose holding period has fully closed in ``close``.

    Dates in ``skip`` (already settled) are left alone, which is what keeps past results frozen.
    """
    h, lag = cfg.labels.horizon, cfg.labels.lag
    bt = cfg.backtest
    idx = close.index
    rows = []
    for date, book in ledger.groupby("signal_date", sort=True):
        if skip and date in skip:
            continue
        d = pd.Timestamp(date)
        if d not in idx:
            continue
        pos = idx.get_loc(d)
        entry_pos, exit_pos = pos + lag, pos + lag + h
        if exit_pos >= len(idx):
            continue
        px0, px1 = close.iloc[entry_pos], close.iloc[exit_pos]
        book = book.set_index("ticker")
        ret = (px1 / px0 - 1.0).reindex(book.index)
        w = book["weight"]
        held = w != 0
        missing = int(ret[held].isna().sum())
        gross = float((w * ret.fillna(0.0)).sum())
        cost = 2.0 * float(w.abs().sum()) * bt.cost_bps / 1e4
        borrow = float(-w[w < 0].sum()) * bt.borrow_bps_annual / 1e4 * h / 252
        px_ret = ret.fillna(0.0)
        n = len(book)
        order = book["score"].rank(ascending=False, method="first")
        k_lo, k_q = max(1, round(n * VARIANT_FRACTION["lo"])), max(1, round(n * VARIANT_FRACTION["q"]))
        lo_gross = float(px_ret[order <= k_lo].mean())
        lo_net = lo_gross - 2.0 * bt.cost_bps / 1e4
        q_gross = 0.5 * float(px_ret[order <= k_q].mean()) - 0.5 * float(px_ret[order > n - k_q].mean())
        q_net = q_gross - 2.0 * 1.0 * bt.cost_bps / 1e4 - 0.5 * bt.borrow_bps_annual / 1e4 * h / 252
        ok = ret.notna()
        ic = float(book.loc[ok, "score"].corr(ret[ok], method="spearman")) if ok.sum() > 10 else float("nan")
        rows.append(
            {
                "signal_date": date,
                "pos": pos,
                "entry_date": str(idx[entry_pos].date()),
                "exit_date": str(idx[exit_pos].date()),
                "gross": gross,
                "net": gross - cost - borrow,
                "market": float(ret.mean()),
                "ic": ic,
                "n_long": int((w > 0).sum()),
                "n_short": int((w < 0).sum()),
                "n_missing": missing,
                "config_hash": str(book["config_hash"].iloc[0]),
                "lo_net": lo_net,
                "lo_excess": lo_net - float(ret.mean()),
                "q_net": q_net,
            }
        )
    return pd.DataFrame(rows, columns=SETTLED_COLS)


def non_overlapping(settled: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Greedy subsample whose holding windows never overlap (positions at least ``horizon`` apart)."""
    keep, last = [], -(10**9)
    for i, pos in enumerate(settled["pos"].to_numpy()):
        if pos - last >= horizon:
            keep.append(i)
            last = pos
    return settled.iloc[keep]


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def summarize(settled: pd.DataFrame, horizon: int, n_recorded: int, n_other_config: int = 0) -> dict:
    out: dict = {
        "n_recorded": n_recorded,
        "n_settled": len(settled),
        "n_other_config": n_other_config,
        "horizon_days": horizon,
    }
    if settled.empty:
        return out | {"n_independent": 0, "verdict": "no settled books yet"}
    settled = settled.sort_values("pos")
    ind = non_overlapping(settled, horizon)
    n = len(ind)
    test = ind.iloc[:MIN_BOOKS]  # the pre-declared test uses exactly the first MIN_BOOKS independent books
    t = _t(test["net"])
    if n < MIN_BOOKS:
        verdict = f"too early: {n} of {MIN_BOOKS} independent books needed before this means anything"
    elif test["net"].mean() > 0 and t >= T_PASS:
        verdict = f"PASS on the first {MIN_BOOKS} independent books: mean net return positive with t >= {T_PASS:g}"
    else:
        verdict = (
            f"NOT PASSING on the first {MIN_BOOKS} independent books: no positive net edge was shown "
            "(the test has low power, so this is 'not shown', not 'disproved')"
        )
    return out | {
        "first_signal": str(settled["signal_date"].iloc[0]),
        "last_signal": str(settled["signal_date"].iloc[-1]),
        "n_independent": n,
        "mean_gross_bps": float(settled["gross"].mean() * 1e4),
        "mean_net_bps": float(settled["net"].mean() * 1e4),
        "mean_net_bps_independent": float(ind["net"].mean() * 1e4),
        "t_net_independent": _t(ind["net"]),
        "t_net_test": t,
        "hit_rate": float((ind["net"] > 0).mean()),
        "mean_ic": float(settled["ic"].mean()),
        "t_ic_independent": _t(ind["ic"]),
        "chain_net": float((1 + ind["net"]).prod() - 1),
        "chain_market": float((1 + ind["market"]).prod() - 1),
        "worst_book": float(settled["net"].min()),
        "n_missing_positions": int(settled["n_missing"].sum()),
        "variants": {
            "long_only_top10": {
                "net_bps": float(ind["lo_net"].mean() * 1e4),
                "excess_bps": float(ind["lo_excess"].mean() * 1e4),
                "t_excess": _t(ind["lo_excess"]),
            },
            "long_short_quintile": {"net_bps": float(ind["q_net"].mean() * 1e4), "t_net": _t(ind["q_net"])},
        },
        "verdict": verdict,
    }


def render_summary(s: dict) -> str:
    h = s["horizon_days"]
    lines = [
        "# Live paper-trading record",
        "",
        "Every trading day the model ranks the universe using only data available that day, and the ranking is "
        "appended to [`ledger.csv`](ledger.csv) before its outcome exists; the git history and the Actions log "
        f"show when. Books are settled {h} trading days after entry into [`settled.csv`](settled.csv) and never "
        "rewritten. Net returns charge a full entry and exit plus borrow on every book (conservative on those "
        "terms; spread and impact are not modelled). This is strong evidence against after-the-fact fitting, not "
        "cryptographic proof.",
        "",
        f"**Success criterion, fixed in advance:** on the first {MIN_BOOKS} independent books (about two years), "
        f"mean net return per book > 0 with t >= {T_PASS:g}, evaluated once. The test has low power, so a failure "
        "means \"not shown\", not \"disproved\". Anything earlier is noise.",
        "",
        f"- Days recorded: **{s['n_recorded']}** · books settled: **{s['n_settled']}** · independent "
        f"(non-overlapping) books: **{s['n_independent']}**"
        + (f" · books from other configurations (excluded): {s['n_other_config']}" if s.get("n_other_config") else ""),
    ]
    if s["n_settled"]:
        lines += [
            f"- First / last signal date: {s['first_signal']} / {s['last_signal']}",
            f"- Mean return per book: gross {s['mean_gross_bps']:.1f} bps, net {s['mean_net_bps']:.1f} bps "
            f"(independent books: net {s['mean_net_bps_independent']:.1f} bps, t = {s['t_net_independent']:.2f})",
            f"- Hit rate (independent books): {s['hit_rate']:.0%} · worst book: {s['worst_book']:.2%}",
            f"- Mean rank IC vs realised return: {s['mean_ic']:.4f} (independent t = {s['t_ic_independent']:.2f})",
            f"- Compounded over independent books: strategy {s['chain_net']:.2%} vs equal-weight universe "
            f"{s['chain_market']:.2%}",
            f"- Held positions with no exit price (booked at 0%): {s['n_missing_positions']}",
        ]
    if s["n_settled"] and s.get("variants"):
        v = s["variants"]
        lines += [
            "",
            "**Pre-declared variants** (same stored ranking, independent books, informational only; they are not "
            "the success criterion). Long-only returns include the market, so judge them by *excess* over the "
            "equal-weight universe.",
            "",
            "| Variant | Mean net per book (bps) | Mean excess vs universe (bps) | t |",
            "| :-- | --: | --: | --: |",
            f"| Long-only, top 10% | {v['long_only_top10']['net_bps']:.1f} | {v['long_only_top10']['excess_bps']:.1f} "
            f"| {v['long_only_top10']['t_excess']:.2f} (excess) |",
            f"| Long-short, top/bottom 20% | {v['long_short_quintile']['net_bps']:.1f} | n/a "
            f"| {v['long_short_quintile']['t_net']:.2f} (net) |",
        ]
    if s.get("n_coarse_days"):
        lines += [
            "",
            f"**Ranking quality:** {s['n_coarse_days']} of {s['n_recorded']} recorded days had a coarse ranking "
            f"(fewer distinct score levels than {COARSE_FRACTION:.0%} of the names, so many names tie and their "
            f"order is arbitrary): {', '.join(s['coarse_dates'])}. The early-stopped LightGBM can end up with "
            "only a few trees. These days stay in the record and in the verdict; they are the shipped model's "
            "behaviour.",
        ]
    lines += ["", f"**Status: {s['verdict']}.**"]
    return "\n".join(lines)


COARSE_FRACTION = 0.5  # a ranking with fewer distinct scores than this share of its names is "coarse"


def ranking_quality(ledger: pd.DataFrame) -> pd.DataFrame:
    """Per signal date: names ranked, distinct score levels, and whether the ranking is coarse.

    A model that early-stopped after a handful of trees produces a few score levels, so most names tie and the
    order inside a tie (and so which names get picked) is arbitrary. Computed from the ledger, so it is
    retroactive and cannot be edited separately from the rankings.
    """
    if ledger.empty:
        return pd.DataFrame(columns=["signal_date", "n_names", "distinct_scores", "coarse"])
    g = ledger.groupby("signal_date")["score"]
    out = pd.DataFrame({"n_names": g.size(), "distinct_scores": g.nunique()}).reset_index()
    out["coarse"] = out["distinct_scores"] < COARSE_FRACTION * out["n_names"]
    return out


def check_coverage(md: MarketData, expected_tickers: int | None) -> None:
    """Refuse to record a partial book: it could never be corrected because the ledger is append-only."""
    have = int(md.close.iloc[-1].notna().sum())
    if have < MIN_COVERAGE * len(md.tickers):
        raise RuntimeError(f"only {have} of {len(md.tickers)} tickers have a price on the last date")
    if expected_tickers and len(md.tickers) < 0.9 * expected_tickers:
        raise RuntimeError(f"only {len(md.tickers)} of {expected_tickers} expected tickers were downloaded")


def run_paper(
    md: MarketData,
    cfg: Config,
    out_dir: str | Path,
    signals: pd.DataFrame | None = None,
    expected_tickers: int | None = None,
    now: datetime | None = None,
) -> dict:
    """Record today's ranking (if new and trustworthy), settle what is due, write the summary."""
    from .signals import latest_signals

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger_path, settled_path = out / "ledger.csv", out / "settled.csv"
    now = now or datetime.now(timezone.utc)
    last = md.close.index.max()
    added, skipped = 0, ""
    entry_day = (last + pd.offsets.BDay(cfg.labels.lag)).date()  # the close the book would be entered at
    close_offset = timedelta(minutes=MARKET_CLOSE_UTC_MINUTES)
    entry_close = datetime.combine(entry_day, time(0), tzinfo=timezone.utc) + close_offset
    if now >= entry_close:
        skipped = (
            f"latest price is from {last.date()}, too old to record honestly: the entry close on {entry_day} "
            "has already happened"
        )
    elif last.date() == now.date() and now.hour * 60 + now.minute < MARKET_CLOSE_UTC_MINUTES:
        skipped = "the market may still be open, so the last bar may be partial"
    if skipped:
        print(f"[paper] not recording: {skipped}")
    else:
        check_coverage(md, expected_tickers)
        if signals is None:
            signals = latest_signals(md, cfg)
        added = record_signals(signals, ledger_path, cfg)

    ledger = _read_csv(ledger_path)
    done = _read_csv(settled_path)
    seen = set(done["signal_date"]) if len(done) else set()
    fresh = settle(ledger, md.close, cfg, skip=seen) if len(ledger) else pd.DataFrame(columns=SETTLED_COLS)
    if len(fresh):
        body = fresh.to_csv(index=False, header=not len(done), lineterminator="\n")
        prior = settled_path.read_text(encoding="utf-8") if len(done) else ""
        _atomic_write(settled_path, prior + body)
        done = _read_csv(settled_path)
    cur = config_hash(cfg)
    mine = done[done["config_hash"] == cur] if len(done) else done
    summary = summarize(
        mine, cfg.labels.horizon, int(ledger["signal_date"].nunique()) if len(ledger) else 0, len(done) - len(mine)
    )
    quality = ranking_quality(ledger)
    summary["n_coarse_days"] = int(quality["coarse"].sum()) if len(quality) else 0
    summary["coarse_dates"] = list(quality.loc[quality["coarse"], "signal_date"]) if len(quality) else []
    (out / "SUMMARY.md").write_text(render_summary(summary) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary | {"rows_added_today": added, "skipped": skipped}
