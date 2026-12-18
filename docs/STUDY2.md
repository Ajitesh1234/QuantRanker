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
