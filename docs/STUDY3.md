# Study 3: does breadth (the whole S&P 500) change the answer? (pre-registered 2026-12-19, before any run)

**Why.** Study 2 found no evidence of a tradable signal from accounting data on about 113 large caps (best median phase
net Sharpe +0.10 across 11 trials, bar +0.30). Two honest readings are possible: there is no signal, or the universe is
too small to see a modest one. Cross-sectional ranking is a breadth game: with about 113 names, each book holds about
11 longs and 11 shorts per sector-neutral slice, so noise dominates. With about 500 names the same true edge is
roughly twice as detectable. That is the only lever with a statistical argument behind it, so it is the one tested here.
It is a test of power, not a search for a nicer number.

## What changes (and what does not)

* Universe: `sp500_dedup` = every current S&P 500 member from Wikipedia, minus the duplicate share classes
  `GOOG`, `FOX`, `NWS` (the company stays through `GOOGL`, `FOXA`, `NWSA`). Today's membership means survivorship flatters
  history, exactly as in the 113-name universe.
* Config: [`config_broad.yaml`](../config_broad.yaml): fundamentals on, 63-day holding (the Study 2 horizon with the
  better median; accounting data moves slowly). Everything else equals the main configuration.
* The live ledgers (`paper/`, `paper_shadow/`, `paper_fund/`) and their configuration hashes are **not touched**.

## Declared trials (the multiple-testing total goes from 11 to 13)

| # | What | How |
|---|------|-----|
| 12 | LambdaRank, 9 price features + 9 fundamentals, S&P 500 (deduplicated), 63-day hold | `python -m quantranker run --config config_broad.yaml --out results_demo\broad63` |
| 13 | **Fixed-weight factor composite**, same universe, folds, dates, costs and backtest | produced by the same run (no extra data pass) |

The composite is a benchmark with **no fitted parameters**. Per date, from sector-neutral cross-sectional ranks:

`composite = mean( value, quality, investment, momentum )` with
`value = (ep + bp) / 2`, `quality = (roe + gpa - accruals) / 3`, `investment = -asset_growth`, `momentum = 12-1M momentum`.
Each pillar is first divided by its own cross-sectional spread on that date, so that a pillar built from three
inputs does not count for less than one built from a single input (averaging ranks shrinks their spread). That
step uses no labels and no returns. A pillar with nothing known on a date contributes zero.

The signs come from the published literature (Sloan 1996 on accruals; Cooper, Gulen and Schill 2008 on asset growth;
Novy-Marx 2013 on gross profitability; Jegadeesh and Titman 1993 on momentum; value is the textbook premium), **not**
from this project's own IC tables. (Those tables disagree on two signs, `bp` and `asset_growth`, in the 113-name sample.
The composite deliberately does not follow them, because choosing signs from our own results would be selection.)
If the composite beats the model, that says a simple hand-built rule extracts what a flexible one cannot, which is
useful to know and is reported as such. If neither works, both are "no evidence".

## Data gates (before any backtest)

1. `python -m quantranker fundamentals --config config_broad.yaml --refresh --ic` must run to completion.
2. Both gap lists (no earnings, and earnings but no market value for over 10% of days) are read. Names with a gap are
   either fixed by a data diagnostic (a predecessor CIK or tag found with `probe_sec.py`, never with a backtest) or
   listed here with the reason. Up to 5% of names may stay unfixed and keep a neutral rank.
3. The spot-check table (AAPL, MSFT, JPM, XOM, KO, GOOGL, DIS, LIN, MDT, AVGO, BLK, ABBV) must look right.
4. Coverage of `ep` must exceed 90% of name-days from 2014 on. If not, the run is not made and the gap is reported.

Fixes made at this stage are data-quality fixes and are written into [FUNDAMENTALS.md](FUNDAMENTALS.md) with the
date. Once the first trial run is started, no data fix is made for this study.

## How it is read (fixed now)

Each of trials 12 and 13 is called **plausible** only if **both** hold: median net Sharpe across the 63 rebalance
phases is **at least +0.30**, and **no phase is negative**. Otherwise: "no evidence". The study report prints the
Bailey and Lopez de Prado luck bar for 13 trials; a result must also clear that bar to be called anything more than
"plausible". The statistic is the median across phases, never the headline book. Alpha t-statistics, IC and
confidence intervals are reported beside it.

## Known limits, stated up front

* **Not independent confirmation.** The 113 names are almost all inside the S&P 500, and the dates (2014-2026 out of
  sample) are the same. This is development evidence on a bigger cross-section, not a fresh holdout. The one-shot holdout
  is used up and is not touched again.
* Survivorship: today's members only. Returns of old years are flattered; delisted losers are missing.
* More names means more data-quality cases in free SEC data. Hence the gates above.
* Names with missing fundamentals sit near the neutral score and rarely reach the long or short tails, so early in the
  sample the composite leans on momentum. Coverage of each input is printed by the data gate, not hidden.
* `fix_scale_errors` (the KO share-count repair) seeds from the median of a company's whole share series. That is the
  one step in the data path that is not strictly causal. It only triggers on genuine factor-of-1,000 reporting errors,
  but it is disclosed here rather than assumed away.
* A 63-day holding period with 8 folds gives few independent books. Confidence intervals will be wide; that is
  reported, not hidden.

## What would not count as evidence

Another universe size, horizon, feature subset, signal weights or sign chosen after seeing results; a single phase,
fold or sub-period picked because it looks good; the composite re-weighted after the fact; any look at the burned
holdout. No third configuration is to be tried on this universe and period. Paper trading only, research software,
not investment advice, no promise of profit.

## Result

*Left empty on purpose. It is filled in only from the user's own run on real data.*
