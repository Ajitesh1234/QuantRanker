"""Market data container, loaders (yfinance + on-disk cache) and a synthetic market generator."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from importlib import resources
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig
from .edgar import FundData


@dataclass
class MarketData:
    """Wide daily panels (date x ticker) of adjusted close and volume, plus static metadata."""

    close: pd.DataFrame
    volume: pd.DataFrame
    sectors: pd.Series
    benchmark: pd.Series | None = None
    fundamentals: FundData | None = None  # point-in-time accounting data (opt-in, see edgar.py)

    def __post_init__(self) -> None:
        if not (self.close.index.is_monotonic_increasing and self.close.index.is_unique):
            raise ValueError("close index must be sorted ascending with no duplicate dates")
        if not self.close.columns.equals(self.volume.columns):
            raise ValueError("close and volume must have identical columns")
        missing = set(self.close.columns) - set(self.sectors.index)
        if missing:
            raise ValueError(f"no sector for tickers: {sorted(missing)[:5]}")
        self.sectors = self.sectors.reindex(self.close.columns).astype(str)

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def truncate(self, end: pd.Timestamp | str) -> MarketData:
        """Return a copy that only contains data up to and including ``end``."""
        bench = self.benchmark.loc[:end] if self.benchmark is not None else None
        fund = self.fundamentals.truncate(end) if self.fundamentals is not None else None
        return MarketData(self.close.loc[:end], self.volume.loc[:end], self.sectors, bench, fund)


# --------------------------------------------------------------------------------------
# Universe
# --------------------------------------------------------------------------------------
# Second share classes of companies already in the bundled universe or listed twice in the index.
SHARE_CLASS_TWINS = frozenset({"GOOG", "FOX", "NWS"})

# Names for which the free SEC data cannot give a market value on over 10% of the days they report earnings, so
# earnings/price and book/price would silently be neutral. Mostly several share classes with no undimensioned total
# (Visa, Berkshire, Constellation, Hershey, Erie, GoDaddy, Ares, KKR, Carvana, Dell), plus combined parent/partnership
# filings and a few partial gaps. Written from the Study 3 data gate output of 2026-12-19 (docs/STUDY3.md); no return
# was used. Applies to the ``sp500_dedup`` universe only.
NO_MARKET_VALUE = frozenset(
    {
        "APO", "ARES", "BKR", "BRK-B", "CVNA", "DELL", "ERIE", "EXE", "GDDY", "HST", "HSY",
        "HWM", "KKR", "KMI", "LYB", "NSC", "REG", "SBAC", "STZ", "V", "VRT",
    }
)  # fmt: skip


def load_universe(spec: str = "bundled") -> pd.DataFrame:
    """Return a DataFrame with columns ``ticker`` and ``sector``."""
    if spec == "bundled":
        text = resources.files("quantranker").joinpath("universe.csv").read_text(encoding="utf-8")
        df = pd.read_csv(StringIO(text))
    elif spec in ("sp500", "sp500_holdout", "sp500_dedup"):
        df = _fetch_sp500()
    else:
        df = pd.read_csv(spec)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper().str.replace(".", "-", regex=False)
    df["sector"] = df["sector"].fillna("Unknown").astype(str)
    if spec == "sp500_holdout":  # every S&P 500 name that was NOT used to develop the model
        df = df[~df["ticker"].isin(load_universe("bundled")["ticker"])]
        df = df[~df["ticker"].isin(SHARE_CLASS_TWINS)]  # near-duplicates of names already used
    elif spec == "sp500_dedup":  # the whole index, one share class per company, market value buildable
        df = df[~df["ticker"].isin(SHARE_CLASS_TWINS | NO_MARKET_VALUE)]
    return df.drop_duplicates("ticker").reset_index(drop=True)[["ticker", "sector"]]


def _fetch_sp500() -> pd.DataFrame:
    import requests

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0 QuantRanker"}, timeout=30)
    resp.raise_for_status()
    table = pd.read_html(StringIO(resp.text))[0]
    return table.rename(columns={"Symbol": "ticker", "GICS Sector": "sector"})[["ticker", "sector"]]


# --------------------------------------------------------------------------------------
# Live download with cache
# --------------------------------------------------------------------------------------
def _cache_files(cfg: DataConfig) -> tuple[Path, Path, Path, Path]:
    d = Path(cfg.cache_dir)
    return d / "close.parquet", d / "volume.parquet", d / "benchmark.parquet", d / "meta.json"


def _download(tickers: list[str], start: str, end: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    closes, vols = [], []
    for i in range(0, len(tickers), 50):
        chunk = tickers[i : i + 50]
        raw = pd.DataFrame()
        for attempt in range(3):
            try:
                raw = yf.download(
                    chunk, start=start, end=end, auto_adjust=True, progress=False, threads=True
                )
                if not raw.empty:
                    break
            except Exception:  # noqa: BLE001 - network flakiness; retry
                pass
            time.sleep(2 * (attempt + 1))
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            c, v = raw["Close"], raw["Volume"]
        else:
            c = raw[["Close"]].rename(columns={"Close": chunk[0]})
            v = raw[["Volume"]].rename(columns={"Volume": chunk[0]})
        closes.append(c)
        vols.append(v)
    if not closes:
        raise RuntimeError("No price data downloaded. Check your internet connection.")
    close = pd.concat(closes, axis=1)
    volume = pd.concat(vols, axis=1)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    volume.index = close.index
    return close.sort_index(), volume.sort_index()


def fetch_market_data(cfg: DataConfig, refresh: bool = False, fundamentals: bool = False) -> MarketData:
    """Download (or load cached) prices for the configured universe; optionally attach SEC fundamentals."""
    md = _fetch_prices(cfg, refresh)
    if fundamentals:
        from .edgar import attach_fundamentals

        md = attach_fundamentals(md, cfg.cache_dir, refresh=refresh)
    return md


def _fetch_prices(cfg: DataConfig, refresh: bool = False) -> MarketData:
    uni = load_universe(cfg.universe)
    tickers = sorted(uni["ticker"])
    cpath, vpath, bpath, mpath = _cache_files(cfg)

    fresh = False
    if not refresh and all(p.exists() for p in (cpath, vpath, mpath)):
        meta = json.loads(mpath.read_text())
        same = meta.get("start") == cfg.start and meta.get("end") == cfg.end
        same = same and meta.get("universe") == cfg.universe and meta.get("tickers") == tickers
        same = same and meta.get("benchmark") == cfg.benchmark
        age_h = (time.time() - meta.get("fetched_at", 0)) / 3600
        fresh = same and (cfg.end is not None or age_h < 24)

    if fresh:
        close, volume = pd.read_parquet(cpath), pd.read_parquet(vpath)
        bench = pd.read_parquet(bpath)["close"] if bpath.exists() else None
    else:
        close, volume = _download(tickers, cfg.start, cfg.end)
        bench = None
        if cfg.benchmark:
            try:
                b, _ = _download([cfg.benchmark], cfg.start, cfg.end)
                bench = b.iloc[:, 0].rename("close")
            except Exception:  # noqa: BLE001 - benchmark is optional
                bench = None
        cpath.parent.mkdir(parents=True, exist_ok=True)
        close.to_parquet(cpath)
        volume.to_parquet(vpath)
        if bench is not None:
            bench.to_frame("close").to_parquet(bpath)
        mpath.write_text(
            json.dumps(
                {
                    "start": cfg.start,
                    "end": cfg.end,
                    "universe": cfg.universe,
                    "benchmark": cfg.benchmark,
                    "tickers": tickers,
                    "fetched_at": time.time(),
                }
            )
        )
    return clean_market_data(close, volume, uni, bench, cfg.min_history_days)


def clean_market_data(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    universe: pd.DataFrame,
    benchmark: pd.Series | None,
    min_history_days: int,
) -> MarketData:
    """Drop thin tickers/days, forward-fill short gaps, align everything."""
    close = close.dropna(axis=1, how="all")
    keep = close.columns[close.notna().sum() >= min_history_days]
    dropped = sorted(set(close.columns) - set(keep))
    if dropped:
        print(f"[data] dropped {len(dropped)} tickers with < {min_history_days} days: {dropped[:10]}")
    close = close[keep]
    volume = volume.reindex(index=close.index, columns=close.columns)
    # a day on which most of the universe has no price is a data hole, not a trading day
    close = close.loc[close.notna().mean(axis=1) > 0.5]
    volume = volume.loc[close.index]
    close = close.ffill(limit=5)  # short gaps only; long gaps stay NaN
    sectors = universe.set_index("ticker")["sector"].reindex(close.columns).fillna("Unknown")
    if benchmark is not None:
        benchmark = benchmark.reindex(close.index).ffill(limit=5)
    return MarketData(close, volume, sectors, benchmark)


# --------------------------------------------------------------------------------------
# Synthetic market (for tests, demos and pipeline validation)
# --------------------------------------------------------------------------------------
def synthetic_market(
    n_tickers: int = 80,
    n_days: int = 2200,
    n_sectors: int = 8,
    seed: int = 0,
    signal: float = 0.0,
    market_drift: float = 0.0005,
    start: str = "2012-01-02",
) -> MarketData:
    """Factor-model market with an optional, weak, *known* predictive signal.

    * ``signal = 0``   -> returns are unpredictable; any honest pipeline must find IC ~ 0.
    * ``signal > 0``   -> each stock has a slowly mean-reverting latent drift (half-life ~45d)
      that trailing-return features can partly recover.

    The market has a strong positive drift and beta is correlated with volatility, so a model
    that merely buys high-vol / high-beta names *would* look profitable here without having
    any real skill. The neutralised pipeline must not.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    tickers = [f"S{i:03d}" for i in range(n_tickers)]
    sector_id = rng.integers(0, n_sectors, n_tickers)
    beta = rng.uniform(0.5, 1.6, n_tickers)
    idio = 0.007 + 0.012 * (beta - 0.5) / 1.1 + rng.uniform(0.0, 0.005, n_tickers)

    log_vol = np.zeros(n_days)
    for t in range(1, n_days):
        log_vol[t] = 0.98 * log_vol[t - 1] + 0.12 * rng.standard_normal()
    mkt_vol = 0.009 * np.exp(log_vol - log_vol.mean())
    mkt = market_drift + mkt_vol * rng.standard_t(6, n_days) / np.sqrt(1.5)
    sec = 0.004 * rng.standard_normal((n_days, n_sectors))
    eps = rng.standard_t(5, (n_days, n_tickers)) / np.sqrt(5 / 3)

    phi = 0.985
    alpha = np.zeros((n_days, n_tickers))
    alpha[0] = rng.standard_normal(n_tickers)
    shocks = rng.standard_normal((n_days, n_tickers)) * np.sqrt(1 - phi**2)
    for t in range(1, n_days):
        alpha[t] = phi * alpha[t - 1] + shocks[t]

    rets = beta * mkt[:, None] + sec[:, sector_id] + idio * eps + signal * 0.0005 * alpha
    rets = np.clip(rets, -0.4, 0.4)
    px0 = rng.uniform(20, 200, n_tickers)
    close = pd.DataFrame(px0 * np.cumprod(1 + rets, axis=0), index=dates, columns=tickers)
    base_vol = rng.lognormal(15, 1.0, n_tickers)
    volume = pd.DataFrame(
        base_vol * np.exp(0.3 * rng.standard_normal((n_days, n_tickers))), index=dates, columns=tickers
    )
    sectors = pd.Series([f"SEC{k}" for k in sector_id], index=tickers)
    bench = pd.Series(100 * np.cumprod(1 + mkt), index=dates, name="close")
    return MarketData(close, volume, sectors, bench)
