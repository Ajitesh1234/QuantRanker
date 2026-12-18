# ruff: noqa: E501
"""Offline diagnostic for the SEC fundamentals cache (no network).

Usage (from the project folder):  python inspect_fund.py XOM KO
Prints, per ticker: which XBRL roles were found and over what dates, the point-in-time table
(net income TTM, shares, equity, assets), and the split / price history seen in the Yahoo cache.
"""

import sys
from pathlib import Path

import pandas as pd

from quantranker.edgar import pit_table

CACHE = Path("data/cache")
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 400)
pd.set_option("display.float_format", lambda x: f"{x:,.4g}")

for tk in sys.argv[1:] or ["XOM", "KO"]:
    tk = tk.upper()
    print("=" * 100, f"\n{tk}")
    p = CACHE / "edgar" / f"{tk}.parquet"
    if not p.exists():
        print("  no cached SEC file:", p)
        continue
    f = pd.read_parquet(p)
    print(f"  {len(f)} fact rows")
    if len(f):
        day = lambda d: str((pd.Timestamp("1970-01-01") + pd.to_timedelta(d, unit="D")).date())  # noqa: E731
        g = f.groupby("role").agg(rows=("val", "size"), first_end=("end", "min"), last_end=("end", "max"), tags=("prio", "nunique"))
        g["first_end"], g["last_end"] = g["first_end"].map(day), g["last_end"].map(day)
        print(g.to_string())
        dur = f[f["role"] == "ni"]
        print("  net-income duration lengths in days (rounded):", sorted((dur["end"] - dur["start"]).round(-1).value_counts().head(8).index.tolist()))
    t = pit_table(f)
    cols = ["ni_ttm", "ni_ttm_1y", "shares", "equity", "assets", "assets_1y"]
    print("\n  point-in-time table (every 4th filing):")
    print(t[cols].iloc[::4].to_string() if len(t) else "  (empty)")
    sh = t["shares"].dropna()
    if len(sh) > 2:
        ratio = (sh / sh.shift(1)).dropna()
        odd = ratio[(ratio > 3) | (ratio < 1 / 3)]
        print("\n  filings where the share count jumped by more than 3x vs the previous filing:")
        print(odd.to_string() if len(odd) else "  none")
    rp = CACHE / "raw_prices.parquet"
    if rp.exists():
        r = pd.read_parquet(rp)
        r = r[r["ticker"] == tk]
        print(f"\n  Yahoo raw prices: {len(r)} rows, {r['date'].min()} -> {r['date'].max()}")
        print("  splits:", r.loc[r["split"] > 0, ["date", "split"]].to_string(index=False) or "none")
