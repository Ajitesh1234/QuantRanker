"""The live-data path (download -> cache -> clean -> run -> README) with yfinance mocked out."""

import json

import pandas as pd
import pytest

from quantranker import cli, data
from quantranker.config import DataConfig
from quantranker.report import README_END, README_START

N = 45


@pytest.fixture()
def fake_yahoo(monkeypatch, tmp_path):
    """Replace the network call with a synthetic market, and count how often it is hit."""
    md = data.synthetic_market(n_tickers=N, n_days=1500, signal=2.0, seed=11)
    close = md.close.copy()
    close["SPY"] = md.benchmark
    close.iloc[:900, 3] = float("nan")  # one ticker that IPO'd late: too little history, must be dropped
    volume = md.volume.copy()
    volume["SPY"] = 1e7
    calls = []

    def fake_download(tickers, start, end):
        calls.append(list(tickers))
        cols = [t for t in tickers if t in close.columns]
        return close[cols].copy(), volume[cols].copy()

    monkeypatch.setattr(data, "_download", fake_download)
    uni = tmp_path / "universe.csv"
    pd.DataFrame({"ticker": md.tickers, "sector": md.sectors.to_numpy()}).to_csv(uni, index=False)
    return uni, calls, md


def _cfg(uni, tmp_path, **kw):
    return DataConfig(universe=str(uni), cache_dir=str(tmp_path / "cache"), min_history_days=1000, **kw)


def test_fetch_cleans_caches_and_reuses_the_cache(fake_yahoo, tmp_path):
    uni, calls, md = fake_yahoo
    cfg = _cfg(uni, tmp_path, end="2020-01-01")
    out = data.fetch_market_data(cfg)
    assert md.tickers[3] not in out.close.columns and out.close.shape[1] == N - 1
    assert out.benchmark is not None and out.benchmark.index.equals(out.close.index)
    assert len(calls) == 2  # one call for the universe, one for the benchmark

    data.fetch_market_data(cfg)
    assert len(calls) == 2  # served from cache

    data.fetch_market_data(_cfg(uni, tmp_path, end="2020-01-01", benchmark="QQQ"))
    assert len(calls) == 4  # a different benchmark invalidates the cache

    data.fetch_market_data(cfg, refresh=True)
    assert len(calls) == 6


def test_cli_run_end_to_end_writes_results_and_updates_readme(fake_yahoo, tmp_path, monkeypatch):
    uni, _, _ = fake_yahoo
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"data:\n  universe: {uni.as_posix()}\n  cache_dir: {(tmp_path / 'cache').as_posix()}\n"
        "  min_history_days: 1000\ncv:\n  n_splits: 3\n  min_train_days: 500\nmodel:\n  n_estimators: 40\n"
    )
    readme = tmp_path / "README.md"
    readme.write_text(f"# T\n{README_START}\nplaceholder\n{README_END}\n")
    out = tmp_path / "results"
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--config", str(cfg_path), "--out", str(out), "--update-readme", "--readme", str(readme)])
    assert e.value.code == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["meta"]["n_tickers"] == N - 1 and m["meta"]["placebo"] is False
    assert "phase_sharpe" in m and "benchmark_index" in m
    text = readme.read_text()
    assert "placeholder" not in text and "Signal quality" in text
    assert f"{out.as_posix()}/equity.png" in text

    sig = tmp_path / "sig.csv"
    with pytest.raises(SystemExit):
        cli.main(["signals", "--config", str(cfg_path), "--out", str(sig)])
    df = pd.read_csv(sig)
    assert len(df) == N - 1 and {"LONG", "SHORT"} <= set(df["side"].dropna())
