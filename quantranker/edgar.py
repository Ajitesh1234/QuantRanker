"""Point-in-time company fundamentals from SEC EDGAR (free, official, filing-date stamped).

Why this exists: every price-only feature set tried so far came back null, so the only honest way
to improve the model is *new information*. Accounting data is the classic source (value, quality,
investment, earnings momentum) and EDGAR's XBRL "companyfacts" API gives it for free **with the
date each number was filed**, which is what makes a backtest honest: a figure is only usable the
day after the filing that first contained it.

Design rules (each is enforced by ``tests/test_edgar.py``):

* A value is usable at close ``t`` only if its filing date is strictly before ``t``.
* Restatements count only from the day they are filed; earlier dates keep the earlier number.
* Trailing-twelve-month figures are rebuilt from what had been filed at the time
  (``FY + current YTD - prior-year YTD``), never from a later cleaned-up history.
* Market value uses the *unadjusted* price level and the share count as reported, linked by the
  stock splits in between, so dividends paid in the future never leak into past valuation ratios.
* Missing data stays missing; the feature layer turns it into a neutral rank, never a guess.

The SEC asks every client to declare itself (``User-Agent: Name email``) and to stay under 10
requests per second. Set ``SEC_USER_AGENT="Your Name you@example.com"`` before downloading.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
MIN_INTERVAL = 0.13  # seconds between requests: ~7.5/s, under the 10/s ceiling
VALID_FORMS = ("10-K", "10-Q", "10-KT", "10-QT", "20-F", "40-F")

# role -> ordered (taxonomy, tag, unit) candidates. Companies change tags over time, so every
# candidate is kept; where two describe the same period the earlier one wins.
DURATION = {
    "ni": [("us-gaap", "NetIncomeLoss", "USD"), ("us-gaap", "ProfitLoss", "USD")],
    "rev": [
        ("us-gaap", "Revenues", "USD"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax", "USD"),
        ("us-gaap", "SalesRevenueNet", "USD"),
    ],
    "gp": [("us-gaap", "GrossProfit", "USD")],
    "cfo": [("us-gaap", "NetCashProvidedByUsedInOperatingActivities", "USD")],
    "shares": [
        ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", "shares"),
        ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic", "shares"),
        # loss-making and two-class companies report one "basic and diluted" count (note the singular "Share")
        ("us-gaap", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted", "shares"),
    ],
}
INSTANT = {
    "equity": [
        ("us-gaap", "StockholdersEquity", "USD"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", "USD"),
    ],
    "assets": [("us-gaap", "Assets", "USD")],
}
# Used for a role only in filings where none of the main candidates appear at all (never alongside them), because
# companies switch tags: AbbVie reported net income as ...AvailableToCommonStockholdersBasic and operating cash flow
# as ...ContinuingOperations until 2016, which left its earnings history empty for four years.
FALLBACK = {
    "ni": [("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic", "USD")],
    "cfo": [("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", "USD")],
}
IMPLIED_PRIO = 9  # rows whose share count was derived as net income / diluted EPS
MIN_EPS_FOR_IMPLIED = 0.10  # EPS is rounded to cents, so NI/EPS is meaningless for tiny EPS
FIELDS = [
    "ni_ttm", "ni_ttm_1y", "rev_ttm", "rev_ttm_1y", "gp_ttm", "cfo_ttm",
    "equity", "assets", "assets_1y", "shares", "period_end",
]  # fmt: skip
FUND_FEATURES = ["ep", "bp", "sp", "gpa", "roe", "accruals", "asset_growth", "earn_chg", "rev_growth"]
# Companies that moved their registration (new legal entity, new CIK) keep their old filings under the old
# CIK; the SEC ticker map only points at the new one. Verified from real runs: XOM's history began in 2025;
# ABBV/AVGO/BLK/DIS/GOOGL/LIN/MDT started 3+ years after their prices. An entry is either a bare CIK or
# ``(cik, (name fragments,))``: with fragments, the old CIK is merged only if the SEC's entity name for it
# contains one of them (upper case), so a mistyped CIK can never mix another company's filings in. An optional
# third item ``"YYYY-MM-DD"`` drops the old CIK's filings made after that date: an old registrant often keeps
# filing as a subsidiary (Apache, Cigna, DuPont, Baker Hughes LLC) with different numbers that must not be mixed in.
# Second batch (2026-12-19), found by the Study 3 data gate (``fundamentals --config config_broad.yaml``): the
# CIKs and dates are from public records, not from any backtest; a CIK that does not match its name is skipped.
EXTRA_CIKS: dict[str, list] = {
    "XOM": [34088],
    "BLK": [(1364742, ("BLACKROCK",))],  # BlackRock holding-company reorganisation, Oct 2024
    "DIS": [(1001039, ("DISNEY", "TWDC"))],  # TWDC Holdco 613 became The Walt Disney Co, Mar 2019
    "GOOGL": [(1288776, ("GOOGLE", "ALPHABET"))],  # Google Inc -> Alphabet holding company, Oct 2015
    "LIN": [(884905, ("PRAXAIR", "LINDE"))],  # Praxair (PX) merged into Linde plc, Oct 2018
    "MDT": [(64670, ("MEDTRONIC",))],  # Medtronic Inc -> Medtronic plc (Covidien), Jan 2015
    "AVGO": [(1649338, ("BROADCOM", "AVAGO")), (1441634, ("AVAGO", "BROADCOM"))],  # Avago -> Broadcom Ltd -> Inc
    "APA": [(6769, ("APACHE",), "2021-02-28")],  # Apache Corp -> APA Corp holding company, Mar 2021
    "APO": [(1411494, ("APOLLO",), "2021-12-31")],  # Apollo Global Management LLC -> new Apollo, Jan 2022
    "BG": [(1144519, ("BUNGE",), "2023-10-31")],  # Bunge Ltd -> Bunge Global SA, Nov 2023
    "BKR": [(808362, ("BAKER HUGHES",), "2017-06-30")],  # Baker Hughes Inc, merged with GE Oil & Gas, Jul 2017
    "CI": [(701221, ("CIGNA",), "2018-12-19")],  # Cigna Corp, merged with Express Scripts (new Cigna), Dec 2018
    "DD": [(30554, ("DU PONT", "DUPONT", "EIDP"), "2017-08-31")],  # E. I. du Pont, merged into DowDuPont, Aug 2017
    "ETN": [(31277, ("EATON",), "2012-11-30")],  # Eaton Corp (Ohio) -> Eaton plc (Cooper), Nov 2012
    "EVRG": [(54507, ("WESTAR", "EVERGY"), "2018-06-03")],  # Westar Energy + Great Plains -> Evergy, Jun 2018
    "ICE": [(1174746, ("INTERCONTINENTAL",), "2013-11-12")],  # old IntercontinentalExchange -> ICE (NYSE), Nov 2013
    "MRVL": [(1058057, ("MARVELL",), "2021-04-19")],  # Marvell Technology Group Ltd -> Marvell Technology Inc
    "TPL": [(97517, ("TEXAS PACIFIC",), "2021-01-10")],  # Texas Pacific Land Trust -> Texas Pacific Land Corp
    "VTRS": [
        (1623613, ("MYLAN",), "2020-11-15"),  # Mylan N.V. + Upjohn -> Viatris, Nov 2020
        (69499, ("MYLAN",), "2015-03-31"),  # Mylan Inc, became a subsidiary of Mylan N.V. in Feb 2015
    ],
    # The ticker map now points Sysco at a new, still empty holding company; the history is under the old CIK.
    "SYY": [(96021, ("SYSCO",))],
}
SCALE_FACTORS = (1e3, 1e6, 1e-3, 1e-6)
STALE_DAYS = 550  # a ticker whose newest filing is older than this has stopped reporting
_EPOCH = np.datetime64("1970-01-01")


# --------------------------------------------------------------------------------------
# Extraction from a companyfacts JSON document
# --------------------------------------------------------------------------------------
def _days(x) -> np.ndarray:
    return (pd.to_datetime(x).to_numpy().astype("datetime64[D]") - _EPOCH).astype(np.int64)


def _filing_key(e: dict) -> tuple:
    return (e.get("accn"), e.get("filed"))


def _usable(e: dict, kind: str) -> bool:
    if not str(e.get("form", "")).startswith(VALID_FORMS) or "end" not in e or "filed" not in e or "val" not in e:
        return False
    return not (kind == "d" and "start" not in e)


def _share_row_usable(e: dict) -> bool:
    """Mirror of what ``_snapshot`` can use: a 2-12 month period that ended within 400 days of the filing."""
    if "start" not in e:
        return False
    length = (pd.Timestamp(e["end"]) - pd.Timestamp(e["start"])).days
    lag = (pd.Timestamp(e["filed"]) - pd.Timestamp(e["end"])).days
    return 55 <= length <= 380 and lag <= 400


def _implied_shares(facts: dict, have: set) -> list[tuple]:
    """Weighted diluted share count as net income / diluted EPS, for filings that report no share count.

    Needed for companies that report shares per class (Alphabet): the SEC's data has no undimensioned total, but
    net income and EPS are published once. Both come from the same filing, so nothing is looked up from the future.
    """
    us = facts.get("us-gaap", {})
    ni = us.get("NetIncomeLoss", {}).get("units", {}).get("USD", [])
    eps_d = us.get("EarningsPerShareDiluted", {}).get("units", {}).get("USD/shares", [])
    eps_bd = us.get("EarningsPerShareBasicAndDiluted", {}).get("units", {}).get("USD/shares", [])
    if not ni or not (eps_d or eps_bd):
        return []

    def by_period(entries: list) -> dict:
        out: dict = {}
        for e in entries:
            if _usable(e, "d") and _filing_key(e) not in have:
                out.setdefault((_filing_key(e), e["start"], e["end"]), set()).add(float(e["val"]))
        return out

    n, p = by_period(ni), {**by_period(eps_bd), **by_period(eps_d)}  # diluted wins where both exist
    rows = []
    for (key, start, end), nv in n.items():
        pv = p.get((key, start, end))
        if not pv or len(nv) != 1 or len(pv) != 1:  # a missing or ambiguous (per-class) value: do not guess
            continue
        (a,), (b,) = nv, pv
        length = (pd.Timestamp(end) - pd.Timestamp(start)).days
        if a > 0 and b >= MIN_EPS_FOR_IMPLIED and 55 <= length <= 380:
            rows.append(("shares", start, end, a / b, key[1], IMPLIED_PRIO))
    return rows


def extract_facts(doc: dict) -> pd.DataFrame:
    """Slim one company's companyfacts document down to the roles this module uses.

    Returns columns ``role, start, end, val, filed, prio`` with dates as integer days since
    1970-01-01 (``start`` is -1 for balance-sheet items). Only 10-K/10-Q-type filings are kept.
    """
    rows: list[tuple] = []
    facts = doc.get("facts", {})
    have: dict[str, set] = {}

    def entries(taxonomy: str, tag: str, unit: str) -> list:
        return facts.get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])

    for table, kind in ((DURATION, "d"), (INSTANT, "i")):
        for role, candidates in table.items():
            for prio, (taxonomy, tag, unit) in enumerate(candidates):
                for e in entries(taxonomy, tag, unit):
                    if _usable(e, kind):
                        rows.append((role, e.get("start"), e["end"], float(e["val"]), e["filed"], prio))
                        if role != "shares" or _share_row_usable(e):  # old comparatives must not block the fallback
                            have.setdefault(role, set()).add(_filing_key(e))
    for role, candidates in FALLBACK.items():
        for j, (taxonomy, tag, unit) in enumerate(candidates):
            for e in entries(taxonomy, tag, unit):
                if _usable(e, "d") and _filing_key(e) not in have.get(role, set()):
                    rows.append((role, e.get("start"), e["end"], float(e["val"]), e["filed"], len(DURATION[role]) + j))
    rows += _implied_shares(facts, have.get("shares", set()))
    if not rows:
        return pd.DataFrame(columns=["role", "start", "end", "val", "filed", "prio"])
    df = pd.DataFrame(rows, columns=["role", "start", "end", "val", "filed", "prio"])
    df["end"], df["filed"] = _days(df["end"]), _days(df["filed"])
    has_start = df["start"].notna()
    df["start"] = -1
    df.loc[has_start, "start"] = _days(pd.Series([r[1] for r in rows])[has_start.to_numpy()])
    return df.drop_duplicates().reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Point-in-time logic
# --------------------------------------------------------------------------------------
def _ttm(d: dict, ref: int | None = None) -> tuple[float, int] | None:
    """Trailing twelve months from fiscal-year and year-to-date durations known so far.

    ``d`` maps ``(start_day, end_day) -> value``. Returns ``(value, period_end_day)`` or None
    when the pieces needed are not all present. ``ref`` ignores periods ending after it.
    """
    annual = [(e, v) for (s, e), v in d.items() if 350 <= e - s <= 380 and (ref is None or e <= ref)]
    if not annual:
        return None
    fy_end, fy_val = max(annual)
    ytd = [(e, e - s, v) for (s, e), v in d.items() if e > fy_end and 55 <= e - s <= 290 and (ref is None or e <= ref)]
    if not ytd:
        return fy_val, fy_end
    y_end, y_len, y_val = max(ytd)
    prior = [
        (abs(e2 - (y_end - 365)), v2)
        for (s2, e2), v2 in d.items()
        if abs(e2 - (y_end - 365)) <= 15 and abs((e2 - s2) - y_len) <= 10
    ]
    if not prior:
        return None
    return fy_val + y_val - min(prior)[1], y_end


def _latest_instant(i: dict) -> tuple[int, float] | None:
    return (max(i), i[max(i)]) if i else None


def _instant_near(i: dict, target: int, tol: int = 25) -> float | None:
    close = [(abs(e - target), v) for e, v in i.items() if abs(e - target) <= tol]
    return min(close)[1] if close else None


def _snapshot(filed: int, dur: dict, ins: dict) -> dict:
    """Everything knowable on the day ``filed`` (usable from the next day)."""
    out: dict = {"eff": filed + 1}
    for role in ("ni", "rev", "gp", "cfo"):
        r = _ttm(dur[role])
        if r is None or filed - r[1] > 400:
            continue
        out[f"{role}_ttm"] = r[0]
        if role in ("ni", "rev"):
            p = _ttm(dur[role], ref=r[1] - 365 + 20)
            if p is not None and abs(p[1] - (r[1] - 365)) <= 20:
                out[f"{role}_ttm_1y"] = p[0]
    eq = _latest_instant(ins["equity"])
    if eq is not None and filed - eq[0] <= 400:
        out["equity"] = eq[1]
    asset = _latest_instant(ins["assets"])
    if asset is not None and filed - asset[0] <= 400:
        out["assets"], out["period_end"] = asset[1], float(asset[0])
        prev = _instant_near(ins["assets"], asset[0] - 365)
        if prev is not None:
            out["assets_1y"] = prev
    sh = [(e, -(e - s), v) for (s, e), v in dur["shares"].items() if 55 <= e - s <= 380]
    if sh:
        end, neg_len, val = max(sh)  # newest period, shortest duration within it
        if filed - end <= 400 and val > 0:
            out["shares"] = val
    return out


def fix_scale_errors(s: pd.Series) -> tuple[pd.Series, int]:
    """Repair filings that reported a quantity in thousands or millions instead of units.

    Seen in real data: KO's share count was 4,290 (millions) in several 2018-2019 filings instead of
    4.29 billion, which made its market value ~0. A value is rescaled only when it is far from the
    previous accepted value *and* x1000 or x1e6 (or the inverse) lands back within a factor of 2.5 of it.
    Genuine splits (2x to 20x) never satisfy that, so they are left alone.
    """
    v = s.to_numpy(dtype=float).copy()
    ok = np.isfinite(v) & (v > 0)
    if ok.sum() < 3:
        return s, 0
    ref, fixed = float(np.median(v[ok])), 0
    for i in np.flatnonzero(ok):
        if not 0.4 < v[i] / ref < 2.5:
            for k in SCALE_FACTORS:
                if 0.4 < v[i] * k / ref < 2.5:
                    v[i] *= k
                    fixed += 1
                    break
        ref = v[i]
    return pd.Series(v, index=s.index), fixed


def pit_table(facts: pd.DataFrame) -> pd.DataFrame:
    """One row per filing date: the fundamentals known after it. Index = first usable day."""
    if facts.empty:
        return pd.DataFrame(columns=FIELDS)
    f = facts.sort_values(["filed", "prio"], ascending=[True, False], kind="stable")
    dur: dict[str, dict] = {r: {} for r in DURATION}
    ins: dict[str, dict] = {r: {} for r in INSTANT}
    rows: list[dict] = []
    current: int | None = None
    for role, start, end, val, filed in zip(f["role"], f["start"], f["end"], f["val"], f["filed"], strict=True):
        filed = int(filed)
        if current is not None and filed != current:
            rows.append(_snapshot(current, dur, ins))
        current = filed
        if role in dur:
            dur[role][(int(start), int(end))] = val  # a later filing overwrites: restatements count from then
        else:
            ins[role][int(end)] = val
    rows.append(_snapshot(current, dur, ins))  # type: ignore[arg-type]
    t = pd.DataFrame(rows)
    t.index = pd.DatetimeIndex(_EPOCH + t.pop("eff").to_numpy().astype("timedelta64[D]"))
    t = t.reindex(columns=FIELDS)
    for col in ("shares", "assets", "assets_1y", "equity"):
        t[col], _ = fix_scale_errors(t[col])
    return t


def asof_wide(tables: dict[str, pd.DataFrame], dates: pd.DatetimeIndex, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Spread each filing snapshot forward over the trading days until the next one replaces it.

    A field missing from a newer snapshot becomes NaN (it is *not* carried from an older one),
    and a ticker is blanked once its newest filing is more than ``STALE_DAYS`` old.
    """
    out = {f: np.full((len(dates), len(tickers)), np.nan) for f in FIELDS}
    out["age"] = np.full((len(dates), len(tickers)), np.nan)
    d64 = dates.to_numpy().astype("datetime64[ns]")
    for j, tk in enumerate(tickers):
        t = tables.get(tk)
        if t is None or t.empty:
            continue
        eff = t.index.to_numpy().astype("datetime64[ns]")
        idx = np.searchsorted(eff, d64, side="right") - 1
        ok = idx >= 0
        age = np.where(ok, (d64 - eff[np.clip(idx, 0, None)]) / np.timedelta64(1, "D"), np.nan)
        ok &= age <= STALE_DAYS
        for f in FIELDS:
            vals = t[f].to_numpy(dtype=float)
            col = np.full(len(dates), np.nan)
            col[ok] = vals[idx[ok]]
            out[f][:, j] = col
        out["age"][ok, j] = age[ok]
    return {k: pd.DataFrame(v, index=dates, columns=tickers) for k, v in out.items()}


# --------------------------------------------------------------------------------------
# Container attached to MarketData
# --------------------------------------------------------------------------------------
@dataclass
class FundData:
    """Wide (date x ticker) point-in-time fundamentals aligned to the price index."""

    frames: dict[str, pd.DataFrame]

    def truncate(self, end: pd.Timestamp | str) -> FundData:
        return FundData({k: v.loc[:end] for k, v in self.frames.items()})

    def __getitem__(self, key: str) -> pd.DataFrame:
        return self.frames[key]


def fundamental_raw(fd: FundData) -> dict[str, pd.DataFrame]:
    """Turn raw fundamentals into the nine candidate features (raw, un-ranked)."""
    g = fd.frames
    mcap, equity, assets = g["mcap"], g["equity"], g["assets"]
    pos_eq = equity.where(equity > 0)
    pos_assets = assets.where(assets > 0)
    f = {
        "ep": g["ni_ttm"] / mcap,
        "bp": pos_eq / mcap,
        "sp": g["rev_ttm"] / mcap,
        "gpa": g["gp_ttm"] / pos_assets,
        "roe": g["ni_ttm"] / pos_eq,
        "accruals": (g["ni_ttm"] - g["cfo_ttm"]) / pos_assets,
        "asset_growth": pos_assets / g["assets_1y"].where(g["assets_1y"] > 0) - 1.0,
        "earn_chg": (g["ni_ttm"] - g["ni_ttm_1y"]) / pos_assets,
        "rev_growth": g["rev_ttm"] / g["rev_ttm_1y"].where(g["rev_ttm_1y"] > 0) - 1.0,
    }
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def market_cap(
    raw_close: pd.DataFrame, total_split: pd.Series, shares: pd.DataFrame, split_at_filing: pd.DataFrame
) -> pd.DataFrame:
    """Market value on the share basis of the filing that supplied the share count.

    ``raw_close`` is split-adjusted only (no dividend adjustment). ``total_split`` is the product
    of all splits per ticker and ``split_at_filing`` the cumulative split factor when the share
    count was filed. Price * total_split / cumulative-split(t) is the price actually quoted at t;
    shares * cumulative-split(t) / cumulative-split(filing) is the share count restated for splits
    since the filing. The cumulative-split(t) terms cancel, leaving the expression below, which
    uses no information from after ``t`` (future splits cancel inside raw_close * total_split).
    """
    return raw_close.mul(total_split, axis=1) * shares / split_at_filing


# --------------------------------------------------------------------------------------
# Network: SEC and Yahoo (not exercised by the offline tests)
# --------------------------------------------------------------------------------------
def _user_agent(explicit: str | None = None) -> str:
    ua = explicit or os.environ.get("SEC_USER_AGENT", "")
    if "@" not in ua:
        raise RuntimeError(
            "The SEC requires every client to identify itself. Set an environment variable first:\n"
            "  Windows cmd:   set SEC_USER_AGENT=Your Name your.email@example.com\n"
            '  Mac/Linux:     export SEC_USER_AGENT="Your Name your.email@example.com"'
        )
    return ua


class _Throttle:
    def __init__(self) -> None:
        self.last = 0.0

    def wait(self) -> None:
        dt = time.monotonic() - self.last
        if dt < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - dt)
        self.last = time.monotonic()


def _get_json(url: str, ua: str, throttle: _Throttle) -> dict | None:
    import requests

    for attempt in range(4):
        throttle.wait()
        try:
            r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=60)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code in (403, 429) or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"SEC request failed repeatedly: {url} (is SEC_USER_AGENT set to a real name and email?)")


def ticker_to_cik(ua: str, throttle: _Throttle) -> dict[str, int]:
    doc = _get_json(TICKERS_URL, ua, throttle) or {}
    return {str(v["ticker"]).upper().replace(".", "-"): int(v["cik_str"]) for v in doc.values()}


def _split_entry(entry) -> tuple[int, tuple[str, ...], str | None]:
    """``(cik, names)`` or ``(cik, names, until)`` -> cik, name fragments, last filing date to keep."""
    return int(entry[0]), tuple(entry[1]), (str(entry[2]) if len(entry) > 2 else None)


def download_facts(
    tickers: list[str],
    cache_dir: str | Path,
    refresh: bool = False,
    max_age_days: float = 2.0,
    user_agent: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch each company's facts (slimmed to the needed roles) with an on-disk cache."""
    cache = Path(cache_dir) / "edgar"
    cache.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    todo: list[str] = []
    for tk in tickers:
        p = cache / f"{tk}.parquet"
        fresh = p.exists() and (time.time() - p.stat().st_mtime) / 86400 < max_age_days
        if fresh and not refresh:
            out[tk] = pd.read_parquet(p)
        elif p.exists() and not refresh and not os.environ.get("SEC_USER_AGENT"):
            out[tk] = pd.read_parquet(p)  # stale cache beats failing when offline from SEC
        else:
            todo.append(tk)
    if not todo:
        return out
    ua, throttle = _user_agent(user_agent), _Throttle()
    cik = ticker_to_cik(ua, throttle)
    missing = [t for t in todo if t not in cik]
    if missing:
        print(f"[edgar] no SEC listing for {len(missing)} tickers: {missing[:12]}")
    for n, tk in enumerate(t for t in todo if t in cik):
        parts = [extract_facts(_get_json(FACTS_URL.format(cik=cik[tk]), ua, throttle) or {})]
        for entry in EXTRA_CIKS.get(tk, []):
            c, names, until = (entry, (), None) if isinstance(entry, int) else _split_entry(entry)
            doc = _get_json(FACTS_URL.format(cik=c), ua, throttle) or {}
            entity = str(doc.get("entityName", ""))
            if names and not any(n in entity.upper() for n in names):
                print(f"[edgar] {tk}: NOT merging CIK {c} (SEC entity is {entity!r}, expected one of {names})")
                continue
            print(f"[edgar] {tk}: merged CIK {c} = {entity!r}") if doc else print(f"[edgar] {tk}: CIK {c} empty")
            old = extract_facts(doc)
            if until is not None:
                old = old[old["filed"] <= (pd.Timestamp(until) - pd.Timestamp("1970-01-01")).days]
            parts.append(old)
        parts = [x for x in parts if len(x)] or parts[:1]  # concatenating an empty frame is deprecated
        facts = pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)
        n_imp = int(facts["filed"][facts["prio"] == IMPLIED_PRIO].nunique()) if len(facts) else 0
        if n_imp:
            print(f"[edgar] {tk}: share count derived as net income / EPS in {n_imp} filings (no reported total)")
        facts.to_parquet(cache / f"{tk}.parquet")
        out[tk] = facts
        if (n + 1) % 25 == 0:
            print(f"[edgar] {n + 1}/{len(todo) - len(missing)} companies downloaded")
    return out


def download_raw_prices(tickers: list[str], cache_dir: str | Path, refresh: bool = False) -> pd.DataFrame:
    """Split-adjusted (not dividend-adjusted) closes and split ratios, one Yahoo call per ticker."""
    import yfinance as yf

    path = Path(cache_dir) / "raw_prices.parquet"
    old = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame()
    have = set(old["ticker"]) if len(old) else set()
    parts = [old] if len(old) else []
    for n, tk in enumerate(t for t in tickers if t not in have):
        for attempt in range(3):
            try:
                h = yf.Ticker(tk).history(period="max", auto_adjust=False, actions=True)
                break
            except Exception:  # noqa: BLE001 - network flakiness
                h = pd.DataFrame()
                time.sleep(2 * (attempt + 1))
        if h.empty or "Close" not in h:
            continue
        idx = pd.to_datetime(h.index).tz_localize(None).normalize()
        split = h["Stock Splits"].to_numpy() if "Stock Splits" in h else np.zeros(len(h))
        parts.append(pd.DataFrame({"ticker": tk, "date": idx, "close": h["Close"].to_numpy(), "split": split}))
        if (n + 1) % 25 == 0:
            print(f"[edgar] raw prices {n + 1} tickers")
    if not parts:
        raise RuntimeError("no raw prices downloaded")
    df = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def build_fund_data(md, facts: dict[str, pd.DataFrame], raw_prices: pd.DataFrame | None) -> FundData:
    """Assemble everything on the market's own trading-day index."""
    dates, tickers = md.close.index, list(md.close.columns)
    tables = {tk: pit_table(facts[tk]) for tk in tickers if tk in facts}
    frames = asof_wide(tables, dates, tickers)

    nan = pd.DataFrame(np.nan, index=dates, columns=tickers)
    mcap = nan.copy()
    if raw_prices is not None and len(raw_prices):
        rp = raw_prices.copy()
        rp["date"] = pd.to_datetime(rp["date"])
        close_raw = rp.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
        close_raw = close_raw.reindex(index=dates, columns=tickers).ffill(limit=5)
        total = pd.Series(1.0, index=tickers)
        ce = pd.DataFrame(1.0, index=dates, columns=tickers)
        for tk, g in rp[rp["split"].fillna(0) > 0].groupby("ticker"):
            if tk not in total.index:
                continue
            ratios = g.sort_values("date").set_index("date")["split"].astype(float)
            total[tk] = float(ratios.prod())
            tab = tables.get(tk)
            if tab is None or tab.empty:
                continue
            cum = ratios.cumprod()
            eff = frames_eff_index(tab, dates)
            known = ~np.isnat(eff)
            at = np.searchsorted(cum.index.to_numpy().astype("datetime64[ns]"), eff[known], side="right") - 1
            vals = np.ones(len(dates))
            vals[known] = np.where(at >= 0, cum.to_numpy()[np.clip(at, 0, None)], 1.0)
            ce[tk] = vals
        mcap = market_cap(close_raw, total, frames["shares"], ce)
    frames["mcap"] = mcap.where(mcap > 0)
    return FundData(frames)


def frames_eff_index(tab: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """For each trading day, the first-usable date of the filing snapshot in force (NaT if none)."""
    eff = tab.index.to_numpy().astype("datetime64[ns]")
    d64 = dates.to_numpy().astype("datetime64[ns]")
    idx = np.searchsorted(eff, d64, side="right") - 1
    return np.where(idx >= 0, eff[np.clip(idx, 0, None)], np.datetime64("NaT", "ns"))


def attach_fundamentals(
    md,
    cache_dir: str | Path = "data/cache",
    refresh: bool = False,
    user_agent: str | None = None,
    refresh_facts: bool = False,
):
    """Download (or load cached) fundamentals for ``md`` and return ``md`` with ``md.fundamentals`` set.

    ``refresh`` re-downloads Yahoo prices (needed daily so today's market value is current); filings
    are re-downloaded only when ``refresh_facts`` is set or the cached copy is over two days old.
    """
    tickers = list(md.close.columns)
    facts = download_facts(tickers, cache_dir, refresh=refresh_facts, user_agent=user_agent)
    raw = download_raw_prices(tickers, cache_dir, refresh=refresh)
    md.fundamentals = build_fund_data(md, facts, raw)
    return md


def coverage_report(md) -> str:
    """Share of names with each feature available, by year: the first thing to read after a download."""
    from .features import cross_sectional  # noqa: F401  (import check only)

    feats = fundamental_raw(md.fundamentals)
    lines = ["Share of tickers with a usable value (by year-end):", "year  " + "  ".join(f"{k:>12}" for k in feats)]
    ends = pd.Series(md.close.index, index=md.close.index).groupby(md.close.index.year).last()
    for yr, d in ends.items():
        lines.append(f"{yr}  " + "  ".join(f"{feats[k].loc[d].notna().mean():>12.0%}" for k in feats))
    return "\n".join(lines)


def history_gaps(md, min_gap_years: float = 3.0) -> list[str]:
    """Tickers whose accounting history starts much later than their price history (e.g. a changed CIK)."""
    g = md.fundamentals["ni_ttm"]
    out = []
    for tk in g.columns:
        px, ni = md.close[tk].first_valid_index(), g[tk].first_valid_index()
        if px is None:
            continue
        if ni is None or (ni - px).days > 365 * min_gap_years:
            out.append(f"{tk} (prices from {px.date()}, earnings from {ni.date() if ni is not None else 'never'})")
    return out


def mcap_gaps(md, min_share: float = 0.10) -> list[str]:
    """Tickers that report earnings but have no market value on more than ``min_share`` of those days.

    A missing market value blanks ``ep``, ``bp`` and ``sp``; the usual cause is a share count the SEC does not
    publish as one number (companies with several share classes report it per class).
    """
    g = md.fundamentals
    out = []
    for tk in g["ni_ttm"].columns:
        has_ni = g["ni_ttm"][tk].notna()
        if not has_ni.any():
            continue
        miss = float((g["mcap"][tk].isna() & has_ni).sum() / has_ni.sum())
        if miss > min_share:
            out.append(f"{tk} (no market value on {miss:.0%} of the days it has earnings)")
    return out


SPOT_NAMES = (
    "AAPL", "MSFT", "JPM", "XOM", "KO", "GOOGL", "DIS", "LIN", "MDT", "AVGO", "BLK", "ABBV",
    "APA", "BKR", "CI", "DD", "ETN", "ICE",
)  # fmt: skip


def spot_check(md, names: tuple[str, ...] = SPOT_NAMES) -> str:
    """Eyeball table: market cap and trailing earnings for well-known names at a few dates."""
    if md.fundamentals is None:
        return "no fundamentals attached"
    g = md.fundamentals
    dates = [md.close.index[min(len(md.close) - 1, int(len(md.close) * q))] for q in (0.15, 0.5, 0.85, 1.0)]
    lines = ["Spot check (market cap and trailing net income in $ billions; compare with what you remember):"]
    for tk in names:
        if tk not in md.close.columns:
            continue
        for d in dates:
            cap, ni = g["mcap"].at[d, tk], g["ni_ttm"].at[d, tk]
            lines.append(f"  {tk:<5} {d.date()}  mcap {cap / 1e9:>9,.1f}   net income {ni / 1e9:>8,.1f}")
    return "\n".join(lines)


def save_facts_summary(facts: dict[str, pd.DataFrame], path: str | Path) -> None:
    Path(path).write_text(json.dumps({k: int(len(v)) for k, v in facts.items()}, indent=1), encoding="utf-8")


def factor_ic_table(md, horizon: int = 21, lag: int = 1) -> pd.DataFrame:
    """Descriptive, single-factor information coefficient for each fundamentals feature.

    Sector-neutral rank of each raw feature vs the beta- and sector-neutral forward return, using
    only names that actually have the feature. This is a *diagnostic*, not a selection tool: nine
    features were looked at, so a lone t-stat near 2 is what chance alone produces.
    """
    from .config import FeatureConfig, LabelConfig
    from .features import cross_sectional, raw_features
    from .labels import forward_returns, make_targets
    from .metrics import daily_rank_ic, ic_summary

    raw = raw_features(md.close, md.volume)
    raw.update(fundamental_raw(md.fundamentals))
    fcfg = FeatureConfig()
    ranks = cross_sectional(raw, FUND_FEATURES, md.sectors, fcfg)
    fwd = forward_returns(md.close, horizon, lag)
    y = make_targets(fwd, raw["beta_120"], md.sectors, LabelConfig(horizon=horizon, lag=lag))["fwd_resid"]
    rows = []
    for n in FUND_FEATURES:
        ic = daily_rank_ic(ranks[f"{n}_cs"], y)
        s = ic_summary(ic, horizon, n_boot=500)
        rows.append(
            {"feature": n, "mean_ic": s["mean"], "t_stat": s["t_stat"], "hit_rate": s["hit_rate"], "days": s["n_days"]}
        )
    return pd.DataFrame(rows).set_index("feature")
