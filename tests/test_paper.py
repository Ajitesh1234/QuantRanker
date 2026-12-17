from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.paper import (
    LEDGER_COLS,
    MIN_BOOKS,
    check_coverage,
    config_hash,
    non_overlapping,
    record_signals,
    render_summary,
    run_paper,
    settle,
    summarize,
)
from quantranker.signals import latest_signals


def _cfg(h=2, lag=1):
    cfg = Config()
    cfg.labels.horizon, cfg.labels.lag = h, lag
    cfg.backtest.cost_bps, cfg.backtest.borrow_bps_annual = 10.0, 252.0 * 100  # borrow 1% per day
    return cfg


def _signals(date, weights, scores=None):
    tick = list(weights)
    return pd.DataFrame(
        {
            "date": date,
            "ticker": tick,
            "sector": "X",
            "score": scores or list(np.linspace(1, 0, len(tick))),
            "rank": range(1, len(tick) + 1),
            "weight": [weights[t] for t in tick],
            "config_hash": "abc",
        }
    )


def test_record_is_append_only_and_idempotent(tmp_path):
    path, cfg = tmp_path / "ledger.csv", _cfg()
    s1 = _signals("2024-01-02", {"A": 0.5, "B": 0.0, "C": -0.5})
    assert record_signals(s1, path, cfg) == 3
    before = path.read_text()
    assert record_signals(s1, path, cfg) == 0 and path.read_text() == before
    assert record_signals(_signals("2024-01-03", {"A": 0.5, "B": 0.0, "C": -0.5}), path, cfg) == 3
    assert path.read_text().startswith(before)  # old rows byte-for-byte untouched
    led = pd.read_csv(path)
    assert list(led.columns) == LEDGER_COLS and led["signal_date"].nunique() == 2


def test_settle_arithmetic_and_timing(tmp_path):
    idx = pd.bdate_range("2024-01-01", periods=6)
    px = {"A": [10, 10, 11, 11, 12.1, 12.1], "B": [10, 10, 10, 10, 9, 9], "C": [5, 5, 5, 5, 5, 5]}
    close = pd.DataFrame(px, index=idx, dtype=float)
    cfg = _cfg(h=2, lag=1)
    ledger = _signals(str(idx[0].date()), {"A": 0.5, "B": -0.5, "C": 0.0}).rename(columns={"date": "signal_date"})
    s = settle(ledger, close, cfg).iloc[0]
    # entry at close of day 1 (lag 1), exit at close of day 3 (horizon 2)
    assert s["entry_date"] == str(idx[1].date()) and s["exit_date"] == str(idx[3].date())
    ret_a, ret_b = 11 / 10 - 1, 10 / 10 - 1
    assert s["gross"] == pytest.approx(0.5 * ret_a - 0.5 * ret_b)
    cost = 2 * 1.0 * 10 / 1e4
    borrow = 0.5 * (252.0 * 100) / 1e4 * 2 / 252
    assert s["net"] == pytest.approx(s["gross"] - cost - borrow)
    assert s["market"] == pytest.approx((ret_a + ret_b + 0.0) / 3)
    # variants: with 3 names, top 10% -> 1 name (A); top/bottom 20% -> 1 name each (A long, C short here by score)
    assert s["lo_net"] == pytest.approx(ret_a - 2 * 10 / 1e4)
    assert s["lo_excess"] == pytest.approx(s["lo_net"] - s["market"])
    q_gross = 0.5 * ret_a - 0.5 * 0.0
    assert s["q_net"] == pytest.approx(q_gross - 2 * 10 / 1e4 - 0.5 * (252.0 * 100) / 1e4 * 2 / 252)
    # a book whose exit price does not exist yet is not settled
    late = _signals(str(idx[4].date()), {"A": 0.5, "B": -0.5, "C": 0.0}).rename(columns={"date": "signal_date"})
    assert settle(late, close, cfg).empty


def test_non_overlapping_and_verdict_thresholds():
    st = pd.DataFrame(
        {"pos": range(100), "net": 0.01, "gross": 0.01, "market": 0.0, "ic": 0.05, "signal_date": "d", "n_missing": 0}
    ).assign(lo_net=0.0, lo_excess=0.0, q_net=0.0)
    ind = non_overlapping(st, 10)
    assert len(ind) == 10 and list(ind["pos"].diff().dropna().unique()) == [10]
    s = summarize(st, 10, 100)
    assert s["verdict"].startswith("too early") and s["n_independent"] == 10
    nets = np.r_[np.full(MIN_BOOKS // 2, 0.02), np.full(MIN_BOOKS // 2, 0.01)]
    big = pd.DataFrame({"pos": range(0, MIN_BOOKS * 10, 10), "net": nets}).assign(
        gross=0.0, market=0.0, ic=0.0, signal_date="d", n_missing=0, lo_net=0.0, lo_excess=0.0, q_net=0.0
    )
    assert summarize(big, 10, 500)["verdict"].startswith("PASS")
    bad = big.assign(net=np.tile([0.01, -0.012], MIN_BOOKS // 2))
    assert summarize(bad, 10, 500)["verdict"].startswith("NOT PASSING")
    assert summarize(pd.DataFrame(), 10, 3)["verdict"] == "no settled books yet"
    assert "Status:" in render_summary(summarize(st, 10, 100))


def test_paper_end_to_end_with_real_model_and_truncated_history(tmp_path):
    md = synthetic_market(n_tickers=30, n_days=900, signal=2.0, seed=5)
    cfg = Config()
    cfg.model.n_estimators = 20
    dates = md.close.index
    for cut in (dates[-45], dates[-44]):  # two "days" recorded in the past, using only data up to that day
        sig = latest_signals(md.truncate(cut), cfg)
        sig.attrs["age_days"] = 0
        assert sig["date"].iloc[0] == str(cut.date())
        record_signals(sig, tmp_path / "ledger.csv", cfg)
    today = latest_signals(md, cfg)
    today.attrs["age_days"] = 0
    now = datetime.combine(dates[-1].date(), datetime.min.time(), tzinfo=timezone.utc).replace(hour=23)
    summary = run_paper(md, cfg, tmp_path, signals=today, now=now)
    assert summary["rows_added_today"] == len(today) and summary["n_recorded"] == 3
    assert summary["n_settled"] == 2  # today's book has no future prices yet
    assert (tmp_path / "SUMMARY.md").exists() and (tmp_path / "settled.csv").exists()
    again = run_paper(md, cfg, tmp_path, signals=today, now=now)
    assert again["rows_added_today"] == 0 and again["n_recorded"] == 3


def test_stale_signal_is_not_recorded(tmp_path):
    md = synthetic_market(n_tickers=30, n_days=900, signal=2.0, seed=5)  # dates are years old
    cfg = Config()
    cfg.model.n_estimators = 10
    s = run_paper(md, cfg, tmp_path)
    assert s["rows_added_today"] == 0 and not (tmp_path / "ledger.csv").exists() and "too old" in s["skipped"]


def _toy_md():
    from quantranker.data import MarketData

    idx = pd.bdate_range("2024-01-01", periods=30)
    close = pd.DataFrame({t: np.linspace(10, 12, 30) for t in "ABCDEFGHIJ"}, index=idx)
    return MarketData(close, close * 1000, pd.Series("X", index=close.columns), None)


def test_ticker_names_that_look_like_missing_values_survive(tmp_path):
    path, cfg = tmp_path / "ledger.csv", _cfg()
    record_signals(_signals("2024-01-02", {"NA": 0.5, "NULL": -0.5, "None": 0.0}), path, cfg)
    from quantranker.paper import _read_csv

    assert list(_read_csv(path)["ticker"]) == ["NA", "NULL", "None"]


def test_empty_ledger_file_is_treated_as_new(tmp_path):
    path, cfg = tmp_path / "ledger.csv", _cfg()
    path.write_text("")
    assert record_signals(_signals("2024-01-02", {"A": 0.5, "B": -0.5}), path, cfg) == 2
    assert path.read_text().splitlines()[0].startswith("signal_date")


def test_settled_results_are_frozen_against_restated_prices(tmp_path):
    md = _toy_md()
    cfg = _cfg(h=3, lag=1)
    sig = _signals(str(md.close.index[5].date()), {"A": 0.5, "B": -0.5, **{t: 0.0 for t in "CDEFGHIJ"}})
    sig.attrs["age_days"] = 0
    now = datetime.combine(md.close.index[-1].date(), datetime.min.time(), tzinfo=timezone.utc).replace(hour=23)
    record_signals(sig, tmp_path / "ledger.csv", cfg)
    first = run_paper(md, cfg, tmp_path, signals=sig, now=now)
    assert first["n_settled"] == 1
    before = (tmp_path / "settled.csv").read_text()
    restated = md.close.copy()
    restated.loc[:, "A"] = restated["A"] * 1.5  # vendor restates history
    from quantranker.data import MarketData

    md2 = MarketData(restated, restated * 1000, md.sectors, None)
    run_paper(md2, cfg, tmp_path, signals=sig, now=now)
    assert (tmp_path / "settled.csv").read_text() == before


def test_books_from_other_configs_are_excluded_from_the_verdict(tmp_path):
    md = _toy_md()
    cfg_a, cfg_b = _cfg(h=3), _cfg(h=3)
    cfg_b.backtest.quantile = 0.2
    assert config_hash(cfg_a) != config_hash(cfg_b)
    now = datetime.combine(md.close.index[-1].date(), datetime.min.time(), tzinfo=timezone.utc).replace(hour=23)
    sig = _signals(str(md.close.index[5].date()), {"A": 0.5, "B": -0.5, **{t: 0.0 for t in "CDEFGHIJ"}})
    sig.attrs["age_days"] = 0
    record_signals(sig, tmp_path / "ledger.csv", cfg_a)
    run_paper(md, cfg_a, tmp_path, signals=sig, now=now)
    s = run_paper(md, cfg_b, tmp_path, signals=sig, now=now)
    assert s["n_settled"] == 0 and s["n_other_config"] == 1


def test_pass_verdict_uses_only_the_first_fifty_independent_books():
    n = MIN_BOOKS + 40
    net = np.r_[np.full(MIN_BOOKS // 2, 0.02), np.full(MIN_BOOKS // 2, 0.01), np.full(40, -0.5)]
    st = pd.DataFrame({"pos": range(0, n * 10, 10), "net": net}).assign(
        gross=0.0, market=0.0, ic=0.0, signal_date="d", n_missing=0, lo_net=0.0, lo_excess=0.0, q_net=0.0
    )
    assert summarize(st, 10, n)["verdict"].startswith("PASS")  # later losses cannot rewrite the pre-declared test


def test_friday_ranking_can_be_recorded_on_the_weekend_or_monday_morning(tmp_path):
    md = _toy_md()  # last bar is a Friday
    cfg = _cfg()
    last = md.close.index[-1]
    assert last.weekday() == 4
    sig = _signals(str(last.date()), {"A": 0.5, "B": -0.5})
    monday_morning = datetime.combine(last.date() + pd.Timedelta(days=3), datetime.min.time(), tzinfo=timezone.utc)
    s = run_paper(md, cfg, tmp_path, signals=sig, now=monday_morning.replace(hour=9, minute=47))
    assert s["rows_added_today"] == 2 and s["skipped"] == ""  # Monday's entry close has not happened yet
    late = monday_morning.replace(hour=22)  # entry close is known: recording now would be dishonest
    assert "too old" in run_paper(md, cfg, tmp_path / "x", signals=sig, now=late)["skipped"]


def test_guards_refuse_partial_stale_and_intraday_data(tmp_path):
    md = _toy_md()
    cfg = _cfg()
    last = md.close.index[-1]
    sig = _signals(str(last.date()), {"A": 0.5, "B": -0.5})
    sig.attrs["age_days"] = 0
    # stale: three days after the last bar
    evening = datetime.combine(last.date(), datetime.min.time(), tzinfo=timezone.utc).replace(hour=23)
    stale = evening + pd.Timedelta(days=3)
    assert run_paper(md, cfg, tmp_path, signals=sig, now=stale)["rows_added_today"] == 0
    # intraday: same calendar day, before the close
    intraday = datetime.combine(last.date(), datetime.min.time(), tzinfo=timezone.utc).replace(hour=15)
    assert "may still be open" in run_paper(md, cfg, tmp_path, signals=sig, now=intraday)["skipped"]
    assert not (tmp_path / "ledger.csv").exists()
    # partial book: many tickers missing on the last bar
    broken = md.close.copy()
    broken.iloc[-1, :6] = np.nan
    from quantranker.data import MarketData

    with pytest.raises(RuntimeError, match="price on the last date"):
        check_coverage(MarketData(broken, broken, md.sectors, None), None)
    with pytest.raises(RuntimeError, match="expected tickers"):
        check_coverage(md, expected_tickers=100)
    check_coverage(md, expected_tickers=10)


def test_ranking_quality_flags_coarse_days_retroactively(tmp_path):
    from quantranker.paper import ranking_quality

    rows = []
    for d, scores in (("2026-12-11", list(np.linspace(1, 0, 20))), ("2026-12-16", [0.1] * 12 + [0.2] * 8)):
        for i, sc in enumerate(scores):
            rows.append({"signal_date": d, "ticker": f"T{i}", "score": sc})
    q = ranking_quality(pd.DataFrame(rows)).set_index("signal_date")
    assert not q.loc["2026-12-11", "coarse"] and q.loc["2026-12-16", "coarse"]
    assert q.loc["2026-12-16", "distinct_scores"] == 2 and q.loc["2026-12-16", "n_names"] == 20
    assert ranking_quality(pd.DataFrame()).empty
