import json

import pandas as pd
import pytest

from quantranker import cli
from quantranker.alerts import format_message, send_telegram
from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.report import README_END, README_START, render_summary, update_readme
from quantranker.signals import latest_signals, save_signals


@pytest.fixture(scope="module")
def signals():
    md = synthetic_market(n_tickers=50, n_days=1100, signal=2.0, seed=3)
    cfg = Config()
    cfg.model.n_estimators = 40
    return md, latest_signals(md, cfg)


def test_latest_signals_are_scored_on_the_last_date_and_consistent(signals):
    md, df = signals
    assert df["date"].iloc[0] == md.close.index[-1].date().isoformat()
    assert df["ticker"].is_unique and len(df) == len(md.tickers)
    assert df["rank"].tolist() == list(range(1, len(df) + 1))  # sorted best -> worst
    assert df["score"].is_monotonic_decreasing
    assert set(df["decile"]) == set(range(1, 11)) and df.loc[0, "decile"] == 10
    longs, shorts = df[df["side"] == "LONG"], df[df["side"] == "SHORT"]
    assert len(longs) > 0 and len(longs) == len(shorts)
    assert longs["score"].mean() > shorts["score"].mean()
    assert longs["weight"].sum() > 0 > shorts["weight"].sum()
    assert df.attrs["feature_lag_days"] == 0  # scored on the very last price date
    assert df.attrs["age_days"] > 365  # synthetic data ends in 2016: staleness is detectable


def test_save_and_alert_message(signals, tmp_path):
    _, df = signals
    path = save_signals(df, tmp_path / "d" / "s.csv")
    back = pd.read_csv(path)
    assert len(back) == len(df)
    msg = format_message(back, top=3)
    assert "Top longs" in msg and "Top shorts" in msg and "not financial advice" in msg
    assert msg.count("score") == 6


def test_telegram_requires_credentials(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    with pytest.raises(RuntimeError, match="TELEGRAM_BOT_TOKEN"):
        send_telegram("hi")


def test_readme_block_is_rewritten_in_place(tmp_path):
    metrics = {
        "meta": {"oos_start": "2015-01-01", "oos_end": "2020-01-01", "n_tickers": 50, "n_folds": 4, "horizon_days": 10},
        "signals": {
            "lambdarank": {
                "ic_raw": {"mean": 0.02, "ci_lo": 0.01, "ci_hi": 0.03, "t_stat": 2.5, "icir": 0.1},
                "decile_spread_bps": 30.0,
                "monotonicity": 0.8,
            }
        },
        "backtest": {
            "lambdarank": {
                "cagr": 0.05, "ann_vol": 0.06, "sharpe": 0.8, "sharpe_ci_lo": 0.1, "sharpe_ci_hi": 1.5,
                "max_drawdown": -0.1, "avg_turnover": 0.9,
                "vs_universe": {"beta": 0.0, "alpha_ann": 0.04, "alpha_t": 1.9},
            }
        },
    }
    mpath = tmp_path / "metrics.json"
    mpath.write_text(json.dumps(metrics))
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n{README_START}\nold\n{README_END}\ntail\n")
    update_readme(readme, mpath, "results")
    text = readme.read_text(encoding="utf-8")
    assert "\nold\n" not in text and text.startswith("# Title") and text.endswith("tail\n")
    assert "LightGBM LambdaRank" in text and "results/equity.png" in text
    assert render_summary(metrics) in text
    bare = tmp_path / "bare.md"
    bare.write_text("no markers here")
    with pytest.raises(ValueError, match="RESULTS"):
        update_readme(bare, mpath)


def test_cli_demo_end_to_end(tmp_path, capsys):
    out = tmp_path / "demo"
    code = None
    try:
        cli.main(["demo", "--out", str(out), "--config", "does_not_exist.yaml"])
    except SystemExit as e:
        code = e.code
    assert code == 0
    for f in ("metrics.json", "equity.png", "ic.png", "deciles.png", "importance.png"):
        assert (out / f).exists(), f
    assert "SYNTHETIC" in capsys.readouterr().out
