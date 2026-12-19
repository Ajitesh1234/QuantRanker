"""SEC fundamentals: the point-in-time rules, split-safe market cap, and the feature wiring."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quantranker.config import Config
from quantranker.data import synthetic_market
from quantranker.edgar import (
    FIELDS,
    FUND_FEATURES,
    FundData,
    asof_wide,
    build_fund_data,
    extract_facts,
    fundamental_raw,
    pit_table,
)
from quantranker.labels import build_panel
from quantranker.paper import config_hash

NI_Q = {  # net income by quarter: (year, quarter) -> value
    (2019, 1): 10, (2019, 2): 20, (2019, 3): 30, (2019, 4): 40,
    (2020, 1): 15, (2020, 2): 25, (2020, 3): 35, (2020, 4): 45,
    (2021, 1): 20, (2021, 2): 30, (2021, 3): 40, (2021, 4): 50,
}  # fmt: skip
Q_END = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
Q_START = {1: "01-01", 2: "04-01", 3: "07-01", 4: "10-01"}


def _entry(start, end, val, filed, form):
    e = {"end": end, "val": float(val), "filed": filed, "form": form, "accn": "x"}
    if start:
        e["start"] = start
    return e


def make_doc(ni_override: dict | None = None, extra: list | None = None) -> dict:
    """A fake companyfacts document: 10-Qs 40 days and 10-Ks 60 days after period end, with comparatives."""
    ni = {**NI_Q, **(ni_override or {})}
    entries: list[dict] = []
    assets: list[dict] = []
    for y in (2019, 2020, 2021):
        for q in (1, 2, 3, 4):
            end = f"{y}-{Q_END[q]}"
            filed = str((pd.Timestamp(end) + pd.Timedelta(days=60 if q == 4 else 40)).date())
            form = "10-K" if q == 4 else "10-Q"
            if q == 4:
                fy = sum(ni[(y, k)] for k in (1, 2, 3, 4))
                entries.append(_entry(f"{y}-01-01", end, fy, filed, form))
                if y > 2019:
                    entries.append(
                        _entry(
                            f"{y - 1}-01-01", f"{y - 1}-12-31", sum(ni[(y - 1, k)] for k in (1, 2, 3, 4)), filed, form
                        )
                    )
            else:
                ytd = sum(ni[(y, k)] for k in range(1, q + 1))
                entries.append(_entry(f"{y}-01-01", end, ytd, filed, form))
                entries.append(_entry(f"{y}-{Q_START[q]}", end, ni[(y, q)], filed, form))
                if y > 2019:
                    pend = f"{y - 1}-{Q_END[q]}"
                    entries.append(
                        _entry(f"{y - 1}-01-01", pend, sum(ni[(y - 1, k)] for k in range(1, q + 1)), filed, form)
                    )
            assets.append(_entry(None, end, 1000 + 10 * (y - 2019) * 4 + 10 * q, filed, form))
    facts = {
        "us-gaap": {
            "NetIncomeLoss": {"units": {"USD": entries + (extra or [])}},
            "Assets": {"units": {"USD": assets}},
        }
    }
    return {"cik": 1, "entityName": "FAKE", "facts": facts}


def d(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def test_ttm_is_rebuilt_from_fiscal_year_plus_ytd_difference():
    t = pit_table(extract_facts(make_doc()))
    # 10-Q for Q2 2020 filed 2020-08-09 -> usable 2020-08-10; TTM = 30+40+15+25
    assert t.loc[d("2020-08-10"), "ni_ttm"] == 110
    # 10-K for FY2020 filed 2021-03-01 -> TTM is the fiscal year
    assert t.loc[d("2021-03-02"), "ni_ttm"] == 15 + 25 + 35 + 45
    # year-ago TTM at that point is FY2019
    assert t.loc[d("2021-03-02"), "ni_ttm_1y"] == 100


def test_value_is_usable_only_from_the_day_after_filing():
    t = pit_table(extract_facts(make_doc()))
    filed = d("2020-08-09")
    assert filed not in t.index and filed + pd.Timedelta(days=1) in t.index
    dates = pd.bdate_range("2020-08-03", "2020-08-14")
    w = asof_wide({"FAKE": t}, dates, ["FAKE"])["ni_ttm"]["FAKE"]
    assert w.loc["2020-08-07"] == 105  # before the Q2 filing only the Q1 figure existed
    assert w.loc["2020-08-10"] == 110


def test_restatement_counts_only_from_its_filing_date():
    restated = [_entry("2020-01-01", "2020-03-31", 99, "2020-12-01", "10-Q")]  # a late amendment of Q1 2020
    base = pit_table(extract_facts(make_doc()))
    amended = pit_table(extract_facts(make_doc(extra=restated)))
    early = d("2020-11-30")
    assert amended.loc[:early].equals(base.loc[:early])  # nothing before the amendment changed
    assert amended["ni_ttm"].dropna().iloc[-1] != base["ni_ttm"].dropna().iloc[-1] or len(amended) > len(base)


def test_table_is_invariant_to_filings_made_after_the_cut():
    facts = extract_facts(make_doc())
    full = pit_table(facts)
    cut = d("2020-09-01")
    trunc = pit_table(facts[facts["filed"] <= (cut - pd.Timestamp("1970-01-01")).days])
    pd.testing.assert_frame_equal(full.loc[:cut], trunc.loc[:cut])


def test_missing_pieces_stay_missing_and_old_filers_go_stale():
    facts = extract_facts(make_doc())
    facts = facts[~((facts["role"] == "ni") & (facts["end"] < (d("2019-12-31") - pd.Timestamp("1970-01-01")).days))]
    t = pit_table(facts)
    assert np.isnan(t["ni_ttm_1y"].iloc[0])
    dates = pd.bdate_range("2021-03-02", "2024-01-01")
    w = asof_wide({"FAKE": pit_table(extract_facts(make_doc()))}, dates, ["FAKE"])["ni_ttm"]["FAKE"]
    assert w.iloc[0] == 120 and np.isnan(w.iloc[-1])  # 550 days after the last filing it is blank


def test_non_annual_filings_and_wrong_units_are_ignored():
    doc = make_doc()
    doc["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        _entry("2021-01-01", "2021-12-31", 9999, "2022-01-05", "8-K")
    )
    assert 9999 not in extract_facts(doc)["val"].to_numpy()


def test_market_cap_survives_a_stock_split():
    dates = pd.bdate_range("2020-01-01", "2020-12-31")
    doc = make_doc()
    doc["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"] = {
        "units": {"shares": [_entry("2020-01-01", "2020-03-31", 100, "2020-05-10", "10-Q")]}
    }
    facts = {"FAKE": extract_facts(doc)}
    split_day = d("2020-09-01")
    px = np.where(
        dates < split_day, 100.0, 50.0
    )  # raw (split-adjusted-only) close seen *after* a 2:1 split is NOT restated here
    rp = pd.DataFrame(
        {"ticker": "FAKE", "date": dates, "close": px / np.where(dates < split_day, 2.0, 1.0), "split": 0.0}
    )
    rp.loc[rp["date"] == split_day, "split"] = 2.0  # Yahoo shows pre-split closes already halved
    md = SimpleNamespace(close=pd.DataFrame({"FAKE": 1.0}, index=dates))
    mcap = build_fund_data(md, facts, rp).frames["mcap"]["FAKE"]
    before, after = mcap.loc["2020-08-28"], mcap.loc["2020-09-02"]
    assert before == pytest.approx(100 * 100.0)  # 100 shares x $100 actual price
    assert after == pytest.approx(
        100 * 2 * 50.0, rel=1e-9
    )  # shares doubled by the split, price halved: market value unchanged
    assert before == pytest.approx(after)


def test_feature_formulas():
    idx = pd.bdate_range("2020-01-01", periods=2)
    cols = ["A", "B"]

    def fr(a, b):
        return pd.DataFrame([[a, b]] * 2, index=idx, columns=cols, dtype=float)

    g = {k: fr(1, 1) for k in FIELDS + ["mcap", "age"]}
    g.update(
        ni_ttm=fr(10, -5),
        mcap=fr(100, 100),
        equity=fr(50, -20),
        rev_ttm=fr(200, 200),
        gp_ttm=fr(80, 80),
        assets=fr(400, 400),
        cfo_ttm=fr(30, 30),
        assets_1y=fr(320, 320),
        ni_ttm_1y=fr(6, 6),
        rev_ttm_1y=fr(160, 160),
    )
    f = fundamental_raw(FundData(g))
    assert set(f) == set(FUND_FEATURES)
    assert f["ep"]["A"].iloc[0] == 0.10 and f["ep"]["B"].iloc[0] == -0.05
    assert f["bp"]["A"].iloc[0] == 0.5 and np.isnan(f["bp"]["B"].iloc[0])  # negative book value has no book-to-price
    assert f["roe"]["A"].iloc[0] == 0.2
    assert f["gpa"]["A"].iloc[0] == 0.2
    assert f["accruals"]["A"].iloc[0] == pytest.approx((10 - 30) / 400)
    assert f["asset_growth"]["A"].iloc[0] == pytest.approx(0.25)
    assert f["earn_chg"]["A"].iloc[0] == pytest.approx(4 / 400)
    assert f["rev_growth"]["A"].iloc[0] == pytest.approx(0.25)


def _with_fake_fundamentals(md, seed=0):
    rng = np.random.default_rng(seed)
    idx, cols = md.close.index, md.close.columns
    g = {k: pd.DataFrame(rng.normal(1, 0.3, md.close.shape), index=idx, columns=cols) for k in FIELDS}
    g["mcap"] = pd.DataFrame(np.exp(rng.normal(5, 1, md.close.shape)), index=idx, columns=cols)
    g["age"] = pd.DataFrame(10.0, index=idx, columns=cols)
    g["gp_ttm"].iloc[:, ::3] = np.nan  # some names never report gross profit
    md.fundamentals = FundData(g)
    return md


def test_panel_with_fundamentals_adds_features_and_keeps_rows():
    md = _with_fake_fundamentals(synthetic_market(n_tickers=40, n_days=700, signal=1.0, seed=3))
    cfg = Config()
    base = build_panel(md, cfg.features, cfg.labels).X
    cfg.features.fundamentals = True
    withf = build_panel(md, cfg.features, cfg.labels).X
    assert {f"{n}_cs" for n in FUND_FEATURES} <= set(withf.columns)
    assert len(withf) == len(base)  # missing gross profit does not drop rows
    assert withf["gpa_cs"].notna().all()


def test_fundamental_features_ignore_the_future():
    md = _with_fake_fundamentals(synthetic_market(n_tickers=40, n_days=700, signal=1.0, seed=4))
    cfg = Config()
    cfg.features.fundamentals = True
    cut = md.close.index[520]
    full = build_panel(md, cfg.features, cfg.labels).X
    trunc = build_panel(md.truncate(cut), cfg.features, cfg.labels).X
    left = full.loc[full.index.get_level_values(0) <= cut]
    pd.testing.assert_frame_equal(left, trunc.loc[trunc.index.get_level_values(0) <= cut], rtol=1e-9, atol=1e-12)


def test_requesting_fundamentals_without_data_fails_loudly():
    md = synthetic_market(n_tickers=40, n_days=600, seed=1)
    cfg = Config()
    cfg.features.fundamentals = True
    with pytest.raises(ValueError, match="fundamentals"):
        build_panel(md, cfg.features, cfg.labels)


def test_live_ledger_config_hash_is_unchanged_by_the_new_switch():
    assert config_hash(Config.from_yaml("config.yaml")) == "2326662c64"
    on = Config.from_yaml("config.yaml")
    on.features.fundamentals = True
    assert config_hash(on) != "2326662c64"


def test_attach_and_diagnostics_run_end_to_end_offline(monkeypatch, tmp_path):
    from quantranker import edgar

    md = synthetic_market(n_tickers=40, n_days=700, signal=1.0, seed=5)
    doc = make_doc()
    doc["facts"]["us-gaap"]["Assets"]["units"]["USD"] = [
        {**a, "val": a["val"] * 1e6} for a in doc["facts"]["us-gaap"]["Assets"]["units"]["USD"]
    ]
    facts = {tk: extract_facts(doc) for tk in md.close.columns}
    raw = pd.concat(
        [
            pd.DataFrame({"ticker": tk, "date": md.close.index, "close": md.close[tk].to_numpy(), "split": 0.0})
            for tk in md.close.columns
        ]
    )
    monkeypatch.setattr(edgar, "download_facts", lambda *a, **k: facts)
    monkeypatch.setattr(edgar, "download_raw_prices", lambda *a, **k: raw)
    md = edgar.attach_fundamentals(md, tmp_path)
    assert md.fundamentals is not None and set(FIELDS) | {"mcap", "age"} <= set(md.fundamentals.frames)
    assert "year" in edgar.coverage_report(md) and "Spot check" in edgar.spot_check(md)
    table = edgar.factor_ic_table(md, horizon=10)
    assert list(table.index) == FUND_FEATURES


def test_scale_errors_are_repaired_but_splits_are_not():
    from quantranker.edgar import fix_scale_errors

    s = pd.Series([2.3e9, 2.3e9, 4290.0, 4290.0, 4.3e9, 4.3e9, 4.3e9, 4.3e6, 4.3e9])
    fixed, n = fix_scale_errors(s)
    assert n == 3 and fixed.between(4.2e9, 4.4e9).sum() == 7 and fixed.iloc[:2].eq(2.3e9).all()
    split = pd.Series([1e9, 1e9, 2e9, 2e9, 14e9, 14e9, 14e9])  # a 2:1 and then a 7:1 split are genuine
    assert fix_scale_errors(split)[1] == 0 and fix_scale_errors(split)[0].equals(split)


def test_pit_table_repairs_a_millions_scaled_share_count():
    doc = make_doc()
    rows = []
    for i, (s, e, f) in enumerate(
        [("2019-01-01", "2019-03-31", "2019-05-10"), ("2019-04-01", "2019-06-30", "2019-08-09"),
         ("2019-07-01", "2019-09-30", "2019-11-09"), ("2019-10-01", "2019-12-31", "2020-02-29"),
         ("2020-01-01", "2020-03-31", "2020-05-10")]
    ):  # fmt: skip
        rows.append(_entry(s, e, 4290 if i in (1, 2) else 4.29e9, f, "10-Q"))
    doc["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": rows}}
    t = pit_table(extract_facts(doc))
    assert t["shares"].dropna().between(4.2e9, 4.4e9).all()


def test_changed_cik_history_is_merged(monkeypatch, tmp_path):
    from quantranker import edgar

    monkeypatch.setenv("SEC_USER_AGENT", "Test Person test@example.com")
    monkeypatch.setattr(edgar, "EXTRA_CIKS", {"AAA": [111]})
    monkeypatch.setattr(edgar, "ticker_to_cik", lambda ua, th: {"AAA": 222})
    old, new = make_doc(), make_doc(ni_override={(2021, 4): 50})
    old["facts"]["us-gaap"].pop("Assets")
    calls = []

    def fake_get(url, ua, th):
        calls.append(url)
        return old if "0000000111" in url else new

    monkeypatch.setattr(edgar, "_get_json", fake_get)
    out = edgar.download_facts(["AAA"], tmp_path, refresh=True)
    assert len(calls) == 2 and len(out["AAA"]) >= len(extract_facts(new))


def _merge_run(monkeypatch, tmp_path, spec, entity):
    from quantranker import edgar

    monkeypatch.setenv("SEC_USER_AGENT", "Test Person test@example.com")
    monkeypatch.setattr(edgar, "EXTRA_CIKS", {"AAA": [spec]})
    monkeypatch.setattr(edgar, "ticker_to_cik", lambda ua, th: {"AAA": 222})
    old, new = make_doc(), make_doc(ni_override={(2021, 4): 50})
    old["entityName"] = entity
    old["facts"]["us-gaap"].pop("Assets")
    new["entityName"] = "NEW CO"
    monkeypatch.setattr(edgar, "_get_json", lambda url, ua, th: old if "0000000111" in url else new)
    return edgar.download_facts(["AAA"], tmp_path, refresh=True)["AAA"], extract_facts(new), extract_facts(old)


def test_extra_cik_with_matching_entity_name_is_merged(monkeypatch, tmp_path, capsys):
    got, new, old = _merge_run(monkeypatch, tmp_path, (111, ("OLD CO",)), "OLD CO INC")
    assert len(got) >= len(new) and "merged CIK 111" in capsys.readouterr().out


def test_extra_cik_with_wrong_entity_name_is_skipped(monkeypatch, tmp_path, capsys):
    got, new, old = _merge_run(monkeypatch, tmp_path, (111, ("OLD CO",)), "SOME OTHER COMPANY")
    assert len(got) == len(new)  # the wrong company's filings must never be mixed in
    assert "NOT merging CIK 111" in capsys.readouterr().out


def test_known_predecessor_ciks_are_declared():
    from quantranker.edgar import EXTRA_CIKS

    declared = "XOM BLK DIS GOOGL LIN MDT AVGO APA BKR CI DD ETN ICE SYY VTRS".split()
    for tk in declared:
        assert EXTRA_CIKS.get(tk), tk


def test_mcap_gaps_lists_names_with_earnings_but_no_market_value():
    from quantranker.edgar import mcap_gaps

    idx = pd.bdate_range("2020-01-01", periods=100)
    ni = pd.DataFrame(1.0, index=idx, columns=["OK", "BAD", "NONE"])
    ni["NONE"] = np.nan  # no earnings at all: not this report's business
    mcap = pd.DataFrame(5.0, index=idx, columns=["OK", "BAD", "NONE"])
    mcap.loc[idx[:90], "BAD"] = np.nan
    md = SimpleNamespace(close=ni.copy(), fundamentals=FundData({"ni_ttm": ni, "mcap": mcap}))
    out = mcap_gaps(md)
    assert len(out) == 1 and out[0].startswith("BAD") and "90%" in out[0]


def _split_tag(doc, cutoff, new_tag="NetIncomeLossAvailableToCommonStockholdersBasic"):
    """Move the net-income facts of filings before ``cutoff`` to another tag (ABBV used a different tag until 2016)."""
    us = doc["facts"]["us-gaap"]
    old = us["NetIncomeLoss"]["units"]["USD"]
    us["NetIncomeLoss"]["units"]["USD"] = [e for e in old if e["filed"] >= cutoff]
    us[new_tag] = {"units": {"USD": [e for e in old if e["filed"] < cutoff]}}
    return doc


def test_net_income_fallback_tag_is_used_for_filings_that_lack_the_main_tag():
    base = pit_table(extract_facts(make_doc()))
    t = pit_table(extract_facts(_split_tag(make_doc(), "2020-06-01")))
    assert t["ni_ttm"].equals(base["ni_ttm"])  # same history as if one tag had been used throughout
    assert t["ni_ttm"].dropna().index.min() < d("2020-06-01")  # not starting at the tag switch


def test_fallback_tag_never_overrides_the_main_tag_in_a_filing():
    doc = make_doc()
    doc["facts"]["us-gaap"]["NetIncomeLossAvailableToCommonStockholdersBasic"] = {
        "units": {"USD": [dict(e, val=e["val"] * 2) for e in doc["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]]}
    }
    assert pit_table(extract_facts(doc)).equals(pit_table(extract_facts(make_doc())))


def test_cash_flow_fallback_tag_is_used_only_when_the_main_tag_is_absent():
    base = make_doc()
    rows = [_entry("2019-01-01", "2019-12-31", 77, "2020-03-01", "10-K")]
    us = base["facts"]["us-gaap"]
    us["NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"] = {"units": {"USD": rows}}
    f = extract_facts(base)
    assert (f[f["role"] == "cfo"]["val"] == 77).all() and len(f[f["role"] == "cfo"]) == 1
    us["NetCashProvidedByUsedInOperatingActivities"] = {"units": {"USD": [dict(rows[0], val=55)]}}
    assert extract_facts(base).query("role == 'cfo'")["val"].tolist() == [55]


def _eps_doc(eps_vals, shares_rows=None):
    doc = make_doc()
    all_ni = doc["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]
    ni = [e for e in all_ni if e["end"] == "2020-12-31" and e["start"] == "2020-01-01"]
    eps = [_entry("2020-01-01", "2020-12-31", v, ni[0]["filed"], "10-K") for v in eps_vals]
    doc["facts"]["us-gaap"]["EarningsPerShareDiluted"] = {"units": {"USD/shares": eps}}
    if shares_rows:
        doc["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": shares_rows}}
    return doc, ni[0]["val"]


def test_shares_are_implied_from_net_income_over_eps_when_the_filing_reports_none():
    doc, ni = _eps_doc([0.5])  # NI for FY2020 is 120
    f = extract_facts(doc)
    assert f.query("role == 'shares'")["val"].tolist() == [pytest.approx(ni / 0.5)]


def test_implied_shares_skip_filings_with_a_real_count_ambiguous_eps_or_tiny_eps():
    real = [_entry("2020-01-01", "2020-12-31", 999.0, "2021-03-01", "10-K")]
    doc, _ = _eps_doc([0.5], shares_rows=real)
    assert extract_facts(doc).query("role == 'shares'")["val"].tolist() == [999.0]
    assert extract_facts(_eps_doc([0.5, 0.6])[0]).query("role == 'shares'").empty  # classes disagree: ambiguous
    assert extract_facts(_eps_doc([0.01])[0]).query("role == 'shares'").empty  # rounding makes NI/EPS meaningless


def test_basic_and_diluted_share_tag_is_read():
    """Loss-making and two-class companies report one 'basic and diluted' count (singular 'Share' in the tag name)."""
    doc = make_doc()
    rows = [_entry("2020-01-01", "2020-03-31", 77.0, "2020-05-10", "10-Q")]
    doc["facts"]["us-gaap"]["WeightedAverageNumberOfShareOutstandingBasicAndDiluted"] = {"units": {"shares": rows}}
    assert extract_facts(doc).query("role == 'shares'")["val"].tolist() == [77.0]


def test_implied_shares_fill_filings_whose_only_share_rows_are_stale_comparatives():
    """A filing carrying only a stale old-tag comparative has no usable count and must not block the fallback."""
    stale = [_entry("2019-01-01", "2019-12-31", 999.0, "2021-03-01", "10-K")]  # ended 14 months before the filing
    doc, ni = _eps_doc([0.5], shares_rows=stale)
    shares = extract_facts(doc).query("role == 'shares'")["val"].tolist()
    assert pytest.approx(ni / 0.5) in shares


def test_implied_shares_fall_back_to_basic_and_diluted_eps_but_prefer_diluted():
    doc, ni = _eps_doc([0.5])
    us = doc["facts"]["us-gaap"]
    only_bd = {"units": {"USD/shares": us.pop("EarningsPerShareDiluted")["units"]["USD/shares"]}}
    us["EarningsPerShareBasicAndDiluted"] = only_bd
    assert extract_facts(doc).query("role == 'shares'")["val"].tolist() == [pytest.approx(ni / 0.5)]
    us["EarningsPerShareDiluted"] = {"units": {"USD/shares": [dict(only_bd["units"]["USD/shares"][0], val=0.4)]}}
    assert extract_facts(doc).query("role == 'shares'")["val"].tolist() == [pytest.approx(ni / 0.4)]


def _until_run(monkeypatch, tmp_path, spec):
    """The new CIK has no facts at all, so whatever comes back is what survived from the predecessor."""
    from quantranker import edgar

    monkeypatch.setenv("SEC_USER_AGENT", "Test Person test@example.com")
    monkeypatch.setattr(edgar, "EXTRA_CIKS", {"AAA": [spec]})
    monkeypatch.setattr(edgar, "ticker_to_cik", lambda ua, th: {"AAA": 222})
    old = make_doc()
    old["entityName"] = "OLD CO INC"
    new = {"cik": 2, "entityName": "NEW CO", "facts": {}}
    monkeypatch.setattr(edgar, "_get_json", lambda url, ua, th: old if "0000000111" in url else new)
    return edgar.download_facts(["AAA"], tmp_path, refresh=True)["AAA"]


def test_predecessor_filings_after_the_cutoff_are_dropped(monkeypatch, tmp_path):
    """The old registrant may keep filing as a subsidiary with different numbers; those must not leak in."""
    got = _until_run(monkeypatch, tmp_path, (111, ("OLD CO",), "2020-06-30"))
    filed = pd.to_datetime(got["filed"], unit="D")
    assert len(got) > 0 and filed.max() <= pd.Timestamp("2020-06-30")
    assert filed.max() > pd.Timestamp("2020-03-01")  # and what was filed before the cutoff is kept


def test_predecessor_without_a_cutoff_keeps_everything(monkeypatch, tmp_path):
    got = _until_run(monkeypatch, tmp_path, (111, ("OLD CO",)))
    assert pd.to_datetime(got["filed"], unit="D").max() > pd.Timestamp("2021-12-01")


def test_every_declared_cutoff_is_a_valid_date_and_a_guarded_entry():
    from quantranker.edgar import EXTRA_CIKS

    for tk, entries in EXTRA_CIKS.items():
        for e in entries:
            if isinstance(e, int):
                continue
            assert len(e) in (2, 3) and e[1], (tk, e)  # a name guard is mandatory for every non-bare entry
            if len(e) == 3:
                pd.Timestamp(e[2])
