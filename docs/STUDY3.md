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

### Gate result, round 1 (2026-12-19, before any backtest)

The gate was run once on the 490 usable names. **It did not pass as written**, and the pass criteria above are left
unchanged here so the failure stays visible:

* 40 names (8.2%) had a gap: 22 with earnings starting 3+ years after their prices, 20 with no market value on over
  10% of their earning days (two names on both lists). The limit was 5%.
* `ep` coverage was 86-89% of tickers in 2014-2017 (limit 90%), 90%+ from 2018.
* The spot check was right (ABBV has no earnings before its 2013 spin-off, as already known).

Reading the gaps, they are three different things, handled differently (all from diagnostics, none from a backtest):

1. **Reorganised companies** (new SEC ID, old filings stranded): APA, APO, BG, BKR, CI, DD, ETN, EVRG, ICE, MRVL, TPL,
   VTRS. Fixed by merging the predecessor CIK, with the entity-name guard from v2.4.6 and a new **filing-date cutoff**,
   because an old registrant often keeps filing as a subsidiary with different numbers (Apache, Cigna, DuPont, Baker
   Hughes LLC). The CIKs and dates are public record; a CIK whose SEC name does not match is skipped and printed.
2. **No share total in the free data** (several share classes, no undimensioned total): V, STZ, BRK-B, HSY, ERIE, GDDY,
   ARES, KKR, CVNA, DELL and probably some others. These cannot be fixed from the SEC `companyfacts` data.
3. **Genuinely no earnings history in US filings** (foreign filers, recent listings, spin-offs): for example CRH, FERG,
   AMCR, SW, TKO, SKYD. Nothing to fix; their fundamentals are unknown, as for a ranking made live.

**Amended gate for round 2 (fixed now, still before any backtest):** after the merges, names in group 2 that still show
a missing market value on over 10% of earning days are **removed from the study universe by an explicit list written
from the gate output** (a data-availability rule, no returns used), because a missing market value silently sets their
earnings/price and book/price to neutral. Group 3 names stay in (their price features are valid). The `ep` coverage
requirement is checked on what remains. If it still fails, the run is not made.

### Gate result, round 2 (2026-12-19, before any backtest)

* 11 of the 12 predecessor merges worked and printed the expected SEC entity names. `DD` was refused by the name guard
  because SEC now calls that CIK "EIDP, INC."; the fragment was added. `APO` merged as "Apollo Asset Management", `VTRS`
  as "Mylan II B.V.", both correct successors.
* Three more were found by the probe: Sysco's ticker now points to a brand-new, empty holding company (the history is
  under the old CIK 96021); Viatris needed the pre-2015 Mylan Inc (CIK 69499) as well as Mylan N.V.; Charter's earnings
  start in 2013 although its filings go back to 2011. Charter is left as it is (one name, three years, neutral rank).
* 21 names still lacked a market value on over 10% of their earning days: APO, ARES, BKR, BRK-B, CVNA, DELL, ERIE, EXE,
  GDDY, HST, HSY, HWM, KKR, KMI, LYB, NSC, REG, SBAC, STZ, V, VRT. The probe shows why: share counts reported per share
  class (Visa, Berkshire, Constellation, Hershey, Erie, GoDaddy, Ares, KKR, Carvana, Dell, Kinder Morgan, SBA), or in
  combined parent and partnership filings (Host, Regency, Vertiv's special-purpose-company history). Per the amended gate
  above, **they are removed from the `sp500_dedup` universe by the explicit list `NO_MARKET_VALUE`** in
  [`data.py`](../quantranker/data.py). No return was used. About 469 names remain.
* Names whose earnings start late because they genuinely had no US filings (AMCR, CRH, FERG, SKYD, SW, TKO, STE) stay in
  with neutral fundamentals until they exist. That is 8 names, 1.7% of the universe.
* **Honest note on the coverage criterion.** "`ep` above 90% of tickers every year from 2014" cannot be met by any data fix:
  the denominator includes companies that were not listed yet (accruals, which needs no market value, is also only 89% in
  2014). The meaningful check is that `ep` is not behind `accruals` because of market-value gaps. In round 2 `ep` trails
  `accruals` by 1-3 points in every year, and the 21 names above are what caused most of that. I am replacing the criterion
  now, before any backtest, and I note that this replacement is easy to pass; the exclusion list and the entity-name
  guards are the real quality controls, and the unmet original criterion stays on record here.

One more gate run (round 3) is made after these changes. It must show no ticker in either gap list except the
8 late-listing names above; any other name it shows is excluded by the same rule, from that output, and the study runs.

### Gate result, round 3 (2026-12-19, before any backtest): PASSED

* Universe: 469 tickers (490 usable minus the 21 in `NO_MARKET_VALUE`; 10 more were already dropped for under 1,000 price
  days: FDXF, GEV, HONA, Q, RDDT, SN, SNDK, SOLV, VLTO, VYLR).
* Merges: DD ("EIDP, INC."), SYY ("Sysco Corporation") and VTRS (both "MYLAN II B.V." and "MYLAN INC.") merged as intended.
* "Earnings but no market value for over 10% of those days": **none**.
* "Earnings start 3+ years after prices": exactly the 8 expected late-listing names, AMCR, CHTR, CRH, FERG, SKYD, STE, SW, TKO.
* `ep` coverage by year-end: 91% (2014), 92% (2015), 93% (2016-2017), 94% (2018), 96% (2019), 97% (2020), 98% (2021), 99%
  (2022-2023), 100% (2024-2026), equal to `accruals` coverage within 1 point in every year from 2014 on (the amended criterion).
* Spot check right, including the new names (APA, CI, DD, ETN, ICE) and DD in 2012 (29.0 billion).
* Descriptive single-factor 21-day IC on the 469 names (exploration, nine features looked at, nothing selected): ep -0.0065
  (t -0.78), bp -0.0142 (-2.44), sp +0.0035 (0.51), gpa +0.0179 (2.21), roe +0.0135 (2.76), accruals -0.0150 (-2.32),
  asset_growth +0.0133 (1.80), earn_chg +0.0043 (0.53), rev_growth +0.0051 (0.77). The composite's signs are **not**
  changed by this table.

Data is now frozen for this study. The two trials are run once each from the same command, with no further data change.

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

*Filled in only from the user's own single run on real data (2026-12-19), copied from the printed output of
`python -m quantranker run --config config_broad.yaml --out results_demo\broad63` (no `--update-readme`). Nothing was
changed between the data gate and this run, and nothing has been rerun.*

469 tickers, out of sample 2014-04-08 to 2026-09-18, 8 purged walk-forward folds, 63-day horizon. Trees per fold
(early stopping, observation only, nothing changed): 18, 23, 10, 108, 110, 4, 24, 26.

**Signal quality** (daily rank IC against the raw forward return over the whole universe; t-stat on non-overlapping samples)

| Signal | Mean IC | 95% CI | t-stat | Top-bottom decile (bps) | Monotonicity |
| :-- | --: | :--: | --: | --: | --: |
| LightGBM LambdaRank (trial 12) | -0.0002 | [-0.0371, 0.0273] | 0.03 | -44 | -0.42 |
| LightGBM regression | 0.0005 | [-0.0425, 0.0297] | 0.05 | -16 | -0.48 |
| Ridge (linear) | -0.0041 | [-0.0491, 0.0262] | -0.16 | -114 | -0.61 |
| 12-1M momentum | -0.0038 | [-0.0372, 0.0269] | -0.34 | 36 | -0.08 |
| 1M reversal | 0.0066 | [-0.0108, 0.0225] | 0.29 | -13 | 0.19 |
| Factor composite, fixed weights (trial 13) | -0.0058 | [-0.0352, 0.0175] | -0.03 | -22 | -0.47 |

**Strategy** (beta-neutral long-short, top/bottom decile per sector, net of 10 bps trading cost and 50 bps/yr borrow;
this table is ONE rebalance phase and is not the pre-registered statistic)

| Strategy | CAGR | Vol | Sharpe [95% CI] | Max DD | Turnover/rebal | Beta | Alpha (ann., t) |
| :-- | --: | --: | :--: | --: | --: | --: | :--: |
| LightGBM LambdaRank | 2.7% | 4.2% | 0.65 [0.1, 1.4] | -12.6% | 81% | 0.03 | 2.4% (1.7) |
| LightGBM regression | 3.5% | 4.6% | 0.78 [0.2, 1.5] | -12.4% | 79% | 0.06 | 2.7% (1.8) |
| Ridge (linear) | 1.9% | 4.4% | 0.45 [-0.1, 1.2] | -15.1% | 79% | 0.01 | 1.9% (1.3) |
| 12-1M momentum | 2.0% | 4.9% | 0.42 [-0.1, 1.0] | -9.8% | 95% | -0.04 | 2.7% (1.7) |
| 1M reversal | -3.1% | 4.6% | -0.66 [-1.3, -0.1] | -33.0% | 160% | -0.01 | -2.9% (-1.9) |
| Factor composite, fixed weights | -1.2% | 3.7% | -0.31 [-0.9, 0.3] | -21.0% | 95% | 0.01 | -1.3% (-1.1) |
| Equal-weight universe (long only) | 16.3% | 14.8% | 1.12 | -18.3% | - | 1.00 | - |
| Benchmark index (long only) | 13.8% | 14.0% | 1.01 | -22.3% | - | 1.00 | - |

**The pre-registered reading** (median net Sharpe across all 63 rebalance phases, at least +0.30, and no negative phase)

| | Phase Sharpe min / median / max | Reading |
| :-- | :--: | :-- |
| Trial 12, LambdaRank | 0.49 / 0.69 / 1.05 | **Plausible** (median above +0.30, no negative phase) |
| Trial 13, factor composite | -0.41 / -0.21 / 0.14 | **No evidence** (median below +0.30, negative phases) |

13-trial luck bar: **0.43**, from `expected_max_sharpe` applied to the 13 phase medians (trials 1 to 11 as recorded in
the earlier sections, then +0.69 for trial 12 and -0.21 for trial 13). The 8-trial version of the same formula gives
0.15, as stated for Study 1. The LambdaRank median of 0.69 is above 0.43, so by the rule it clears the luck bar. The bar
is approximate: it uses the dispersion of the trials, and trial 12 itself widens that dispersion.

### What this does and does not say

* **Plausible is a development label, not a finding.** Same period as the earlier studies, today's S&P 500 members only
  (survivorship), and the 113 earlier names sit inside this universe. It is not independent confirmation, and the burned
  holdout was not touched.
* **The economics are small.** Net CAGR 2.7% at 4.2% volatility, against 16.3% for the equal-weight universe. The
  beta-adjusted alpha is 2.4% a year with t = 1.7, below the usual t = 2 convention. The headline Sharpe confidence
  interval [0.1, 1.4] is wide.
* **The IC and the book disagree, and this is unexplained.** LambdaRank has a mean IC of -0.0002 (t 0.03), a negative
  top-bottom decile spread and negative monotonicity, yet its sector-neutral, beta-neutral book has a positive net Sharpe
  in all 63 phases. The regression, Ridge and momentum books also show positive Sharpe with an IC near zero or negative.
  The IC and decile columns are measured on the raw cross-section of the whole universe, while the book ranks within
  sectors and scales by beta, so part of the book's return may come from how it is built rather than from the ranking
  skill. See the descriptive follow-up below, which reads the already printed run and selects or changes nothing.
* **The composite did not work.** The fixed-weight factor composite, whose signs come from the literature, has a negative
  median phase Sharpe. The simple rule did not extract what the model did.
* The regression and Ridge phase ranges were not printed by the report and are not claimed here.
* **Nothing is tuned afterwards.** No third configuration is run on this universe and period. The live paper ledgers
  remain the judge. A ledger on this 63-day configuration would need 50 independent books of 63 trading days each (about
  12.5 years) to reach the pre-declared success rule, so it would be weak evidence for a long time.

### Descriptive follow-up (2026-12-20), from `metrics.json` and `backtest_periods.csv` of the same run

Nothing was selected, changed or rerun. This only reads files the single run already wrote. It does not alter the
pre-registered reading above.

**1. The raw IC is zero, but the IC against the beta- and sector-neutral forward return is large.** The models are
trained on that neutral target, so this is the IC they aim at (still out of sample, walk-forward).

| Signal | IC vs raw return (t) | IC vs neutral return (t) |
| :-- | --: | --: |
| LightGBM LambdaRank | -0.0002 (0.03) | 0.0624 (3.12) |
| LightGBM regression | 0.0005 (0.05) | 0.0801 (3.63) |
| Ridge (linear) | -0.0041 (-0.16) | 0.0807 (3.97) |
| 12-1M momentum | -0.0038 (-0.34) | 0.0097 (0.37) |
| 1M reversal | 0.0066 (0.29) | 0.0040 (-0.45) |
| Factor composite, fixed weights | -0.0058 (-0.03) | 0.0040 (0.47) |

**2. What the model leans on.** Reported feature importance (not causal, and it says nothing about direction):
risk and liquidity features 0.746 (beta_120 0.432, dollar_vol_60 0.110, vol_120 0.103, idio_vol_120 0.061, vol_60 0.023,
vol_20 0.017); the nine SEC fundamentals 0.203; momentum, reversal and the other price features 0.051. The model is
mostly sorting names by risk, not picking stocks on accounting data.

**3. The book is not beta-neutral in practice.** Mean contribution per 63-day period: long leg +2.00%, short leg -1.19%,
gross 0.81%, net 0.69%. The beta-neutral scaling in `backtest.py` never shrinks a leg below 0.5, and the resulting net
dollar exposure sits at its +0.25 maximum in 39 of the 50 rebalances. Average beta exposure is -0.06, and it drifts to
-0.21 in 2026. Long low-beta names against short high-beta names, with the hedge capped, leaves the book net short beta
while the market rises.

**4. The result is front-loaded** (50 books of one rebalance phase, split 25 and 25):

| | First 25 (2014-04-08 to 2020-04-09) | Last 25 (2020-07-10 to 2026-07-20) |
| :-- | --: | --: |
| Mean net return per book | 1.15% | 0.24% |
| Sharpe of the book returns (mean / sd x 2, rough) | 1.44 | 0.19 |
| Short-leg contribution per book | -0.79% | -1.59% |
| Mean beta exposure | -0.02 | -0.10 |
| Rebalances at the net-exposure cap | 14 | 25 |

By year the mean net return per book was negative in 2022 (-0.15%), 2025 (-1.42%) and 2026 (-0.30%, three books).
Without the five best books the mean net return falls from 0.69% to 0.29%.

**5. How this should be read.**

* The pattern fits a low-risk tilt (long low-beta, short high-beta) judged in beta-adjusted terms. That is an old,
  well-known effect, not a discovery of this project, and it worked in the first half of the sample and much less in the
  second.
* "All 63 phases positive" is robustness to the rebalance date. The phases re-sample the same price history, so they are
  not 63 independent confirmations.
* A possible artifact cannot be excluded with 50 books. The neutral target subtracts a trailing beta times the
  equal-weight market return, and estimation error in a trailing beta can by itself give a risk ranking a positive neutral
  IC when the market rises. The book's measured beta is 0.025 (t 0.61), so there is no sign of market exposure, but that
  estimate is too imprecise to settle it.
* The pre-registered label for trial 12 stays "plausible". The follow-up lowers confidence in it rather than raising it.
  No change to the model, the book or the data follows from this, and none is made.
