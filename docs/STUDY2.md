# Study 2: does adding company fundamentals create a signal? (pre-registered 2026-12-17)

**Why.** Every price-only variant tried so far came back null in development (9 trials, best median
net Sharpe +0.03, below the luck bar). Re-arranging the same price information is unlikely to change that.
The honest way forward is *new information*. Accounting data is the classic source: value (cheap vs expensive),
quality (profitable, conservative accounting), investment (asset growth) and earnings momentum.
It is free from the SEC with the date each number was filed, which makes a clean point-in-time test possible
([`quantranker/edgar.py`](../quantranker/edgar.py), 12+ tests including look-ahead, restatement and split checks).

**The nine features** (each sector-neutral, ranked per date; missing = neutral rank, never a guess):
`ep` earnings/price, `bp` book/price, `sp` sales/price, `gpa` gross profit/assets, `roe`, `accruals`
(net income minus operating cash flow, over assets), `asset_growth`, `earn_chg` (change in trailing earnings over
assets), `rev_growth`. They are added to the existing price features; nothing else about the model changes.

**Known limits, stated up front.**
* The default universe is about 113 liquid large caps. Value and quality premia are weak and unstable in
  large caps. A null result here would not say the factors never work in smaller or broader universes.
* Share counts come from the income statement's weighted-average diluted shares, which lag buybacks slightly.
* Today's S&P 500 membership means survivorship flatters old results.
* Free data has errors. `python -m quantranker fundamentals --ic` prints coverage and a spot-check table. **Read it
  before reading any backtest.** If a well-known company's market value looks wrong, stop and report it.

## Declared trials (counted toward the multiple-testing total, which is now 11)

| # | Config | What changes vs the main configuration |
|---|--------|----------------------------------------|
| 10 | [`config_fund.yaml`](../config_fund.yaml) | `features.fundamentals: true` only (10-day holding, as in the live ledger) |
| 11 | [`config_fund63.yaml`](../config_fund63.yaml) | same, but a 63-day holding period (accounting data moves slowly) |

Each is run **once**: `python -m quantranker run --config config_fund.yaml --out results_demo\fund10` and the same
for `config_fund63.yaml` / `fund63` (no `--update-readme`). No other value is to be tried afterwards. The descriptive
single-factor table (`fundamentals --ic`) is exploration, not a trial, and nothing is selected from it.

## How the development runs are read (fixed now, before any result)

A fundamentals configuration is called **plausible** only if **both** hold: the median net Sharpe across
rebalance phases is **at least +0.30**, and **no phase is negative**. Anything less is reported as "no evidence".
For comparison the price-only reference is: median phase Sharpe -0.15 (10-day) and +0.03 (best of 8 trials).
"Plausible" does not mean "works": it only earns the forward test below the same status the other models have.

The one-shot holdout is **already used and is not touched again**. A second look at the same 2014-2026 period
would not be independent.

## Forward test (the real judge)

The daily GitHub Action also records `paper_fund/` using `config_fund.yaml`, from the same prices as `paper/`
and `paper_shadow/`. It is judged by the same rule as the others: first 50 independent books, mean net return above
zero with t >= 2. It starts whatever the development runs say, because it costs nothing and its result is announced
by rule, not by hope. It needs a GitHub secret named `SEC_USER_AGENT` (value: `Your Name your@email.com`). Without it
that step fails harmlessly and the other ledgers are unaffected.

## What would not count as evidence

A different feature subset, horizon or weighting chosen after seeing results; a single factor picked from the IC table;
a better-looking backtest from any later tweak; anything on the burned holdout. Paper trading only, no promises of profit.

## Result of the development runs (2026-12-19; run once each, data version at commit 4950189)

Both trials were run exactly as declared above, with no change between them. Out-of-sample windows are the usual 8 purged
walk-forward folds on the same 113 names. The reading rule was fixed before either result existed.

| | Trial 10 (10-day) | Trial 11 (63-day) |
|---|---|---|
| Out-of-sample window | 2014-01-22 to 2026-12-02 | 2014-04-08 to 2026-09-17 |
| LambdaRank mean IC (t) | -0.0089 (-0.88) | -0.0157 (-1.24) |
| Net Sharpe, headline book [95% CI] | -0.13 [-0.7, 0.5] | 0.35 [-0.2, 0.8] |
| Alpha, annualised (t) | -1.6% (-1.3) | 0.7% (0.4) |
| Max drawdown / turnover per rebalance | -15.1% / 42% | -6.3% / 84% |
| **Phase Sharpe min / median / max** | **-0.46 / -0.23 / -0.13** | **-0.06 / 0.10 / 0.37** |
| Median >= +0.30 and no negative phase? | No (median -0.23, every phase negative) | No (median 0.10, one phase negative) |
| **Reading** | **no evidence** | **no evidence** |

**Verdict: neither configuration is plausible, so neither earns anything beyond the forward ledger it already has.**

* The 0.35 shown in Trial 11's strategy table is the headline book, which is one rebalance phase out of 63. It is not
  the pre-registered statistic. The pre-registered one is the median across phases: 0.10.
* Trial 10 is not better than price-only: its median phase Sharpe (-0.23) is slightly below the price-only -0.15, well
  within the Sharpe standard error of about 0.29, so the honest reading is "no difference", not "fundamentals hurt".
* In several folds early stopping kept only 1 to 5 trees (for example folds 3 to 5 of Trial 10), as in Trial 9: the
  validation data gave the model nothing to keep learning. Recorded as an observation; nothing was changed because of it.
* Best median phase Sharpe across all 11 trials is now +0.10 (Trial 11), below the +0.30 bar.
* Data caveat, disclosed in [FUNDAMENTALS.md](FUNDAMENTALS.md): several data problems were found through the coverage,
  spot-check and gap reports and fixed before these two runs. No fix was chosen by looking at a backtest.

**What this does not say.** It does not say accounting factors are worthless. It says that on 113 large caps, with the
free data and the pre-declared model, there is no evidence of a tradable signal. The universe is small, so a modest
true edge would not show up; the ledgers (`paper/`, `paper_shadow/`, `paper_fund/`) remain the test that matters.
No further trial is to be run on this universe and period.
