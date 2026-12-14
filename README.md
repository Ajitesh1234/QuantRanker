<div align="center">

# QuantRanker

**Leakage-safe cross-sectional stock ranking with LightGBM LambdaRank.**
Purged walk-forward validation · beta- and sector-neutral targets · honest statistics · live signals dashboard

[![CI](https://github.com/Ajitesh1234/QuantRanker/actions/workflows/ci.yml/badge.svg)](https://github.com/Ajitesh1234/QuantRanker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
![Lint](https://img.shields.io/badge/lint-ruff-261230)

</div>

Most "ML for stocks" repos show a beautiful equity curve that evaporates in live trading, because of look-ahead
bias, overlapping labels, or a hidden bet on the market itself. **QuantRanker is built the other way round:
the pipeline has to prove it is not fooling itself before any result is believed.**

```mermaid
flowchart LR
    A[Prices and volume] --> B[16 point-in-time<br/>technical features]
    B --> C[Sector-neutral<br/>cross-sectional ranks]
    A --> D[Neutral targets<br/>beta- and sector-adjusted<br/>forward return]
    C --> E[LightGBM LambdaRank<br/>purged walk-forward]
    D --> E
    E --> F[Out-of-sample scores]
    F --> G[IC, deciles,<br/>bootstrap CIs]
    F --> H[Beta-neutral long-short<br/>costs + borrow]
    F --> I[Live signals<br/>dashboard / Telegram]
```

## Why it is different

| Most repos | QuantRanker |
| :-- | :-- |
| Features and labels checked "by eye" for leakage | A test recomputes every feature on **truncated and scrambled futures** and demands identical values ([`tests/test_no_lookahead.py`](tests/test_no_lookahead.py)) |
| Random or naive time splits | **Purged expanding walk-forward**: no training label's return window reaches into a test window |
| Rewards the model for owning high-beta stocks in a bull market | Targets are **beta- and sector-neutral**; the portfolio is beta-neutral; alpha and beta vs the market are reported |
| One headline Sharpe | Block-bootstrap **confidence intervals**, overlap-corrected t-stats, Sharpe across all 10 rebalance phases, and four baselines under identical costs |
| "Trust me" | **Known-answer synthetic markets** the pipeline must pass, plus a **placebo mode** (shuffled training labels) that checks the evaluation harness cannot manufacture an edge |

## Quick start

```bash
git clone https://github.com/Ajitesh1234/QuantRanker.git
cd QuantRanker
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m quantranker demo                # 15 s, offline, synthetic data: see the whole pipeline work
python -m quantranker run --update-readme # real data (yfinance): research run + refresh the results below
python -m quantranker signals             # score the latest trading day
streamlit run app.py                      # dashboard
```

`python -m quantranker validate` runs the known-answer checks described [below](#trust-but-verify).

## Results

<!-- RESULTS:START -->
_Out-of-sample 2014-01-22 to 2026-11-25 · 113 tickers · 8 purged walk-forward folds · 10-day horizon._

**Signal quality** (daily Spearman rank IC against the raw forward return; t-stat uses non-overlapping samples; CI is a 3x-horizon block bootstrap; the decile spread is market-relative, not beta-adjusted: the alpha column below is the beta-adjusted evidence)

| Signal | Mean IC | 95% CI | t-stat | ICIR | Top-bottom decile (bps) | Monotonicity |
| :-- | --: | :--: | --: | --: | --: | --: |
| LightGBM LambdaRank | -0.0048 | [-0.0184, 0.0098] | -0.04 | -0.033 | -21 | -0.60 |
| LightGBM regression | 0.0004 | [-0.0132, 0.0133] | 0.19 | 0.003 | -30 | -0.03 |
| Ridge (linear) | -0.0102 | [-0.0265, 0.0055] | -0.86 | -0.061 | -35 | -0.95 |
| 12-1M momentum | 0.0104 | [-0.0053, 0.0246] | 1.35 | 0.064 | 9 | 0.35 |
| 1M reversal | 0.0076 | [-0.0039, 0.0203] | 0.79 | 0.053 | -0 | 0.33 |

**Strategy** (beta-neutral long-short, top/bottom decile, net of 10 bps trading cost and 50 bps/yr borrow)

| Strategy | CAGR | Vol | Sharpe [95% CI] | Max DD | Turnover/rebal | Beta | Alpha (ann., t) |
| :-- | --: | --: | :--: | --: | --: | --: | :--: |
| LightGBM LambdaRank | -0.7% | 4.7% | -0.13 [-0.6, 0.4] | -16.8% | 58% | 0.08 | -1.9% (-1.5) |
| LightGBM regression | -1.3% | 4.9% | -0.23 [-0.7, 0.3] | -29.4% | 66% | 0.05 | -2.0% (-1.4) |
| Ridge (linear) | -0.9% | 5.1% | -0.16 [-0.7, 0.4] | -19.7% | 61% | 0.07 | -1.9% (-1.4) |
| 12-1M momentum | 1.0% | 6.8% | 0.18 [-0.4, 0.7] | -24.1% | 42% | -0.06 | 2.1% (1.1) |
| 1M reversal | -3.2% | 4.9% | -0.63 [-1.2, -0.1] | -36.4% | 119% | 0.02 | -3.5% (-2.5) |
| Equal-weight universe (long only) | 16.0% | 15.3% | 1.05 | -32.8% | - | 1.00 | - |
| Benchmark index (long only) | 12.9% | 15.1% | 0.88 | -31.1% | - | 1.00 | - |

_Sharpe of the LambdaRank book across all 10 possible rebalance phases: min -0.34 / median -0.15 / max 0.00. A result that depends on the phase is noise._

> **Read this with the caveats below.** Universe = today's large caps (survivorship bias), only 10 bps of linear costs, no market impact. Treat absolute numbers as optimistic; the comparison between rows (same data, same costs) is what carries information.

![Equity curve](results/equity.png)

![Information coefficient](results/ic.png)

<p align="center"><img src="results/deciles.png" width="48%"> <img src="results/importance.png" width="48%"></p>
<!-- RESULTS:END -->

> The universe is today's large-cap stocks, which builds in **survivorship bias**, and costs are linear.
> Absolute numbers are optimistic. Read the *differences between rows*, which share data and costs.
> See [Limitations](#limitations).

## Does it get better? A pre-planned study

<!-- STUDY:START -->
_8 configurations were declared in advance and all 8 are shown, scored on the same dates (2014-07-30 to 2026-11-10). Selection rule: highest median net Sharpe across all rebalance phases (LambdaRank long-short, after costs). The dispersion below is the price of looking 8 times._

**Development universe** (bundled large caps)

| Trial | Horizon | Buffer | Resid. mom. | IC raw (t) | IC neutral (t) | Gross Sharpe | Net Sharpe | Net Sharpe, phases min / median / max | Alpha t | Turnover |
| :-- | --: | --: | :-: | --: | --: | --: | --: | :--: | --: | --: |
| h10-buf0-base | 10d | 0% | no | -0.0060 (-0.3) | 0.0129 (1.8) | 0.19 | -0.15 | -0.41 / -0.18 / -0.03 | -1.2 | 58% |
| h21-buf0-base | 21d | 0% | no | -0.0158 (-1.4) | 0.0037 (0.0) | 0.10 | -0.19 | -0.28 / -0.07 / 0.08 | -0.3 | 94% |
| h10-buf10-base | 10d | 10% | no | -0.0060 (-0.3) | 0.0129 (1.8) | 0.32 | 0.08 | -0.35 / -0.22 / 0.08 | -0.5 | 40% |
| h21-buf10-base | 21d | 10% | no | -0.0158 (-1.4) | 0.0037 (0.0) | 0.16 | -0.08 | -0.23 / -0.08 / 0.18 | -0.0 | 73% |
| h10-buf0-resmom | 10d | 0% | yes | 0.0020 (0.7) | 0.0069 (1.2) | 0.25 | -0.22 | -0.58 / -0.25 / 0.03 | -1.6 | 75% |
| h21-buf0-resmom **(selected)** | 21d | 0% | yes | -0.0000 (0.0) | 0.0116 (1.0) | 0.14 | -0.15 | -0.35 / 0.03 / 0.24 | -0.6 | 88% |
| h10-buf10-resmom | 10d | 10% | yes | 0.0020 (0.7) | 0.0069 (1.2) | 0.18 | -0.14 | -0.46 / -0.14 / 0.07 | -1.5 | 54% |
| h21-buf10-resmom | 21d | 10% | yes | -0.0000 (0.0) | 0.0116 (1.0) | 0.23 | -0.00 | -0.29 / 0.02 / 0.22 | 0.0 | 67% |

Rough yardstick for luck: with 8 trials the best is expected to reach a Sharpe of about **0.15** by chance (Bailey and Lopez de Prado), and the selected trial's median Sharpe is 0.03, so it does **not** clear that bar. Treat the bar as generous to the model: the trials share data and models (the buffer changes only the portfolio, not the signal), so their spread understates luck. The standard error of a Sharpe over this window is about **0.29**, which is the more honest scale for what differences mean.

**One-shot confirmation** on 377 S&P 500 stocks never used in development (2014-07-30 to 2026-11-10), run once with the selected configuration.

| Configuration | IC raw (t) | IC neutral (t) | Gross Sharpe | Net Sharpe, phases median | Alpha (ann., t) | Beta | Turnover |
| :-- | --: | --: | --: | --: | :--: | --: | --: |
| h21-buf0-resmom (selected) | 0.0054 (0.6) | 0.0374 (3.4) | 0.83 | 0.42 | 1.6% (1.3) | 0.05 | 80% |
| h10-buf0-base (default, control) | 0.0024 (0.4) | 0.0306 (3.6) | 0.83 | 0.44 | 0.8% (0.6) | 0.10 | 60% |

**Verdict: NOT CONFIRMED.** Criterion fixed in advance: holdout net alpha t-stat >= 2.0 AND median net Sharpe across rebalance phases > 0.

_Caveats: the holdout stocks are today's S&P 500 members, so survivorship bias can flatter results there too; it covers the same calendar period as development, so market-wide regimes are shared; the alpha t-stat is plain OLS from the first rebalance phase (the Sharpe criterion uses all phases)._

![Holdout equity curve](study/holdout/equity.png)
<!-- STUDY:END -->

The first real run showed a very small signal that trading costs consumed. Instead of trying settings until
something looked good, `python -m quantranker study` runs a protocol that was written down **before** any
result was seen:

1. **Eight trials, declared in advance:** horizon {10, 21 days} x rank buffer {off, 10%} x residual-momentum
   features {off, on}. All eight are reported, not only the best. Every trial is scored on the same
   out-of-sample dates, so a feature with a longer warm-up cannot win by being judged on an easier stretch.
2. **Development universe:** the bundled 113 large caps. One trial is selected by a fixed rule: highest median
   net Sharpe across all rebalance phases (ties go to the simpler configuration).
3. **Holdout:** the selected configuration (plus the default, as a control) is run **once** on S&P 500 stocks
   that were never used in development (second share classes such as GOOG are dropped). The selection is
   written to disk first, and a second holdout run is refused unless you force it. No tuning follows.
4. **Luck yardstick:** with 8 looks, the best Sharpe is expected to be positive by chance. The study prints a
   rough threshold (Bailey and Lopez de Prado) and the standard error of a Sharpe over the window. The threshold
   is generous to the model because the trials share data, so the standard error is the more honest scale.
5. **Verdict rule, fixed in advance:** holdout net alpha t-stat >= 2.0 **and** median net Sharpe across
   rebalance phases > 0. Anything less is reported as NOT CONFIRMED.

The expected outcome is allowed to be "no": a clean negative result with the full table is still a result.
The holdout download is large (about 390 tickers; plan for 4 GB+ of RAM and a few minutes). Holdout names are
today's index members and cover the same calendar period as development, so survivorship bias and shared market
regimes apply there too: a pass there is encouraging, not proof. The grid itself was chosen after the first
real run, so the true search space is larger than 8.

## Stress tests: crises and regimes

<!-- STRESS:START -->
_Scores are out-of-sample (each period was scored by a model trained on earlier data only), though the design choices were made knowing this history. Resolution is one 10-day rebalance period, so a shock shorter than that is averaged into its period. A period belongs to an episode by its signal date; its holding window then runs about two weeks past the date shown, so the first and last days of an episode are only partly covered. Episodes hold few periods, so read each row as an anecdote, not a statistic. IC is the mean of the daily rank IC inside the window, so it samples more dates than the return columns. The episode list was fixed in code before any result was seen; episodes the out-of-sample window does not cover are listed, not hidden._

**LightGBM LambdaRank: named episodes**

| Episode | Window | Periods | Strategy | Universe | Worst period | Max DD | Hit rate | IC |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| China devaluation sell-off | 2015-08-17 to 2015-10-02 | 3 | -0.9% | 8.7% | -1.9% | -1.9% | 33% | 0.060 |
| Oil / China sell-off | 2016-01-04 to 2016-02-11 | 2 | -0.8% | 3.1% | -0.5% | -0.8% | 0% | 0.151 |
| Volmageddon | 2018-01-26 to 2018-04-02 | 4 | -0.0% | 2.3% | -0.4% | -0.8% | 50% | 0.009 |
| Q4 2018 sell-off | 2018-10-01 to 2018-12-24 | 6 | -5.0% | -3.3% | -2.3% | -5.0% | 17% | -0.051 |
| COVID crash | 2020-02-19 to 2020-03-23 | 3 | -2.9% | -26.7% | -3.1% | -5.0% | 33% | 0.022 |
| COVID rebound | 2020-03-24 to 2020-06-08 | 5 | -1.7% | 27.7% | -1.9% | -3.6% | 20% | 0.039 |
| Vaccine rotation | 2020-11-02 to 2021-02-26 | 8 | -8.0% | 15.8% | -2.9% | -8.0% | 25% | -0.078 |
| 2022 bear market | 2022-01-03 to 2022-10-12 | 19 | -1.4% | -17.1% | -2.2% | -5.7% | 42% | 0.026 |
| Bank crisis | 2023-03-08 to 2023-04-28 | 4 | 2.6% | 3.3% | -0.2% | -0.2% | 75% | 0.083 |
| Tariff shock | 2025-04-02 to 2025-05-30 | 4 | -0.8% | 8.2% | -0.5% | -0.8% | 0% | -0.180 |

**LightGBM LambdaRank: by market direction**

| Market condition | Periods | Mean universe return | Mean strategy return | Hit rate | Worst period |
| :-- | --: | --: | --: | --: | --: |
| Market's worst 10% of periods | 33 | -5.05% | -0.44% | 36% | -3.1% |
| Market down (all) | 108 | -2.27% | -0.17% | 42% | -3.1% |
| Market up (all) | 216 | 2.09% | 0.05% | 56% | -2.6% |
| Market's best 10% of periods | 33 | 5.34% | 0.20% | 58% | -2.6% |
| All periods | 324 | 0.64% | -0.02% | 51% | -3.1% |

**LightGBM LambdaRank: by volatility regime** (trailing 60-day realised volatility of the universe)

| Regime | Periods | Mean universe return | Mean strategy return | Sharpe | Hit rate |
| :-- | --: | --: | --: | --: | --: |
| Calm (vol < 15%) | 219 | 0.52% | 0.01% | 0.03 | 55% |
| Normal (15-25%) | 84 | 0.46% | -0.12% | -0.56 | 43% |
| Stressed (vol > 25%) | 21 | 2.65% | 0.04% | 0.18 | 43% |

**12-1M momentum: named episodes**

| Episode | Window | Periods | Strategy | Universe | Worst period | Max DD | Hit rate | IC |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| China devaluation sell-off | 2015-08-17 to 2015-10-02 | 3 | -3.9% | 8.7% | -3.4% | -3.9% | 33% | -0.006 |
| Oil / China sell-off | 2016-01-04 to 2016-02-11 | 2 | -4.0% | 3.1% | -3.6% | -4.0% | 0% | -0.100 |
| Volmageddon | 2018-01-26 to 2018-04-02 | 4 | 1.7% | 2.3% | -1.3% | -1.3% | 75% | 0.073 |
| Q4 2018 sell-off | 2018-10-01 to 2018-12-24 | 6 | 1.0% | -3.3% | -1.1% | -1.1% | 33% | -0.045 |
| COVID crash | 2020-02-19 to 2020-03-23 | 3 | 6.2% | -26.7% | 0.8% | 0.0% | 100% | 0.065 |
| COVID rebound | 2020-03-24 to 2020-06-08 | 5 | -0.7% | 27.7% | -2.5% | -4.7% | 40% | -0.018 |
| Vaccine rotation | 2020-11-02 to 2021-02-26 | 8 | -7.9% | 15.8% | -4.1% | -7.9% | 38% | -0.095 |
| 2022 bear market | 2022-01-03 to 2022-10-12 | 19 | -1.7% | -17.1% | -2.9% | -7.4% | 42% | -0.006 |
| Bank crisis | 2023-03-08 to 2023-04-28 | 4 | 0.8% | 3.3% | -1.3% | -1.3% | 75% | 0.088 |
| Tariff shock | 2025-04-02 to 2025-05-30 | 4 | 0.5% | 8.2% | -0.9% | -0.9% | 75% | 0.015 |

**1M reversal: named episodes**

| Episode | Window | Periods | Strategy | Universe | Worst period | Max DD | Hit rate | IC |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| China devaluation sell-off | 2015-08-17 to 2015-10-02 | 3 | 0.7% | 8.7% | -1.1% | -1.1% | 67% | 0.061 |
| Oil / China sell-off | 2016-01-04 to 2016-02-11 | 2 | -2.0% | 3.1% | -1.8% | -2.0% | 0% | -0.075 |
| Volmageddon | 2018-01-26 to 2018-04-02 | 4 | -1.7% | 2.3% | -1.1% | -2.3% | 25% | -0.030 |
| Q4 2018 sell-off | 2018-10-01 to 2018-12-24 | 6 | -0.2% | -3.3% | -1.4% | -1.6% | 50% | 0.009 |
| COVID crash | 2020-02-19 to 2020-03-23 | 3 | -0.9% | -26.7% | -1.1% | -1.1% | 33% | 0.023 |
| COVID rebound | 2020-03-24 to 2020-06-08 | 5 | 1.2% | 27.7% | -1.1% | -1.1% | 80% | 0.041 |
| Vaccine rotation | 2020-11-02 to 2021-02-26 | 8 | -2.9% | 15.8% | -1.3% | -4.2% | 38% | -0.028 |
| 2022 bear market | 2022-01-03 to 2022-10-12 | 19 | -0.8% | -17.1% | -1.7% | -3.2% | 42% | 0.001 |
| Bank crisis | 2023-03-08 to 2023-04-28 | 4 | -2.8% | 3.3% | -1.6% | -2.8% | 0% | -0.026 |
| Tariff shock | 2025-04-02 to 2025-05-30 | 4 | -3.8% | 8.2% | -1.9% | -3.8% | 0% | -0.010 |

_Volatility-regime Sharpes rest on few, clustered periods (the stressed bucket is dominated by a handful of episodes), so treat them as rough._

![Stress episodes](stress/stress.png)
<!-- STRESS:END -->

An average Sharpe says little about the weeks that matter. `stress` re-reads the same out-of-sample run
through a fixed list of named crises (the list lives in [`stress.py`](quantranker/stress.py); episodes the test
window does not cover are listed, not hidden), the market's worst and best 10% of periods, and three volatility
regimes. Scores are out-of-sample, so no period was scored by a model that had seen it, although the design
choices were made knowing this history. Resolution is one 10-day rebalance period, a period belongs to an
episode by its signal date (its holding window runs about two weeks past it), and an episode holds only a few
periods, so read each row as an anecdote rather than a statistic.

## Live paper trading: the test a backtest cannot easily fake

Every weekday after the US close a GitHub Action ([`paper.yml`](.github/workflows/paper.yml)) trains on the
data that exists that day, ranks the universe, and appends the **whole ranking** to
[`paper/ledger.csv`](paper/ledger.csv). Ten trading days after entry the book is settled against real prices
into [`paper/settled.csv`](paper/settled.csv), and a settled book is never rewritten, even if a data vendor
restates prices. [`paper/SUMMARY.md`](paper/SUMMARY.md) reports the running record.

- **What it gives you:** each ranking is committed before its outcome exists, and the git history and Actions
  log show when. That is strong evidence against fitting after the fact. It is not cryptographic proof.
- **What it does not remove:** the universe is the fixed bundled list, so a stock delisted in future has no exit
  price (counted and shown in the summary, booked at 0%). Costs are 10 bps per side plus 50 bps/yr borrow, charged
  on a full entry and exit for every book; spread and impact are not modelled.
- **Success criterion, fixed in advance:** on the first 50 independent (non-overlapping) books, about two years,
  mean net return per book above zero with t >= 2, evaluated once. The test has low power (a real annual Sharpe of
  0.5 passes about one time in ten), so a failure means "not shown", not "disproved". Until then the summary says
  "too early" and means it.
- **Safeguards:** the run refuses to record a partial universe, a stale price, or an intraday bar, and books made
  under a different configuration are excluded from the verdict.

## Trust but verify

Passing these checks does not prove a strategy works. **Failing them proves it is broken.** The same pipeline
is run on three synthetic markets with a strong upward drift, beta correlated with volatility, and fat tails,
exactly the conditions under which a lazy "buy volatile stocks" model looks like a genius.

| Synthetic world | Mean IC | 95% CI | t-stat | Net Sharpe | Alpha t-stat | Beta to market |
| :-- | --: | :--: | --: | --: | --: | --: |
| No predictable signal | -0.0041 | [-0.031, 0.024] | -0.53 | -0.44 | -0.79 | -0.01 |
| Planted weak signal | 0.0651 | [0.042, 0.092] | 4.20 | 1.89 | 3.49 | 0.03 |
| Planted signal + shuffled training labels (placebo) | 0.0168 | [-0.005, 0.036] | 1.45 | -0.01 | 0.11 | -0.03 |

* **No signal →** IC is indistinguishable from zero, the book has no alpha and no market exposure, even though the
  market drifts up and high-beta names earn more.
* **Planted signal →** found, with a confidence interval that excludes zero.
* **Placebo →** same market, but the model is trained on labels shuffled within each date. The edge vanishes, so
  the evaluation harness (scoring, alignment, backtest) cannot manufacture performance from noise. Note what this
  does *not* cover: look-ahead hidden *inside a feature* survives a placebo (shuffled labels cannot exploit it),
  which is why the truncation tests above exist.

<p align="center"><img src="docs/validation/ic.png" width="88%"><br><sub>Synthetic data (planted signal). It validates the machinery and says nothing about real markets.</sub></p>

The 88 tests also pin down: purge arithmetic, turnover/cost accounting, beta-neutral weights, sector balance,
bootstrap behaviour under autocorrelation, and the CLI end to end. CI runs them on Python 3.10, 3.11 and 3.12.

## How it works

**Timing.** The signal uses data up to the close of day *t*. The trade happens at the close of *t+1* (never the
same bar) and is held 10 trading days. The label is exactly that return, and the backtest earns exactly that
number.

**Features (16, all point-in-time).** 12-1 and 6-1 month momentum, 1-week and 1-month reversal, 20/60/120-day
volatility and their ratio, 120-day beta, idiosyncratic volatility, distance to the 52-week high, 50/200-day trend,
RSI-14, 60-day skewness, 21-day max return, and 60-day dollar volume. Every feature is demeaned within its sector
and rank-transformed to [-0.5, 0.5] on each date, so the model sees relative standing, never market level.

**Targets.** `forward return − trailing_beta × market forward return`, demeaned within sector, ranked per date and
cut into 5 relevance grades. The model is paid for stock selection, not for owning beta.

**Validation.** Expanding-window walk-forward (8 folds by default). The last `lag + horizon = 11` dates before each
test block are purged, because the label dated *t* contains returns up to *t+11*. There is deliberately **no
embargo after the test block**: in forward-only walk-forward no training row ever follows a test row, so there is
nothing to embargo. Early stopping uses a separate validation slice that is purged from the fitting data in the
same way.

**Model.** `LGBMRanker` with `lambdarank`, one query group per date, shallow trees (15 leaves), 300 minimum
samples per leaf and strong regularisation. Importance comes from exact TreeSHAP (`pred_contrib`), averaged over
folds.

**Baselines (same data, same costs, same portfolio rules).** 12-1M momentum, 1M reversal, a Ridge regression on the
same features, and the same LightGBM trained with a regression objective. The last one shows whether the ranking
objective earns its keep. (On the synthetic worlds above the linear Ridge is competitive, as it should be: the planted
signal is linear in past returns. Real markets decide the real answer.)

**Portfolio.** Long the top and short the bottom decile *inside every sector* (rounded per sector with at least one
name per side, sectors under 5 names skipped, so the effective fraction runs a little above 10%), rebalanced every
10 days. Because 10 rebalance phases exist, all 10 are run and the spread of Sharpe ratios is reported. The
heavier-beta leg is scaled down so portfolio beta is about zero. Costs: 10 bps per unit of traded notional (turnover
measured on drifted weights) plus 50 bps a year of borrow on the short book. The book is beta-neutral and
approximately, not exactly, dollar-neutral; the average net exposure is saved in `metrics.json`.

**Statistics.** IC is the daily Spearman rank correlation. Because 10-day returns overlap, consecutive daily ICs share
nine days of information, so the t-stat uses non-overlapping samples and the confidence interval comes from a
moving-block bootstrap with blocks of three horizons (persistent signals such as momentum keep IC autocorrelated
well beyond the label overlap). Sharpe ratios get a block-bootstrap CI. Alpha and beta come from an OLS of net returns on
market returns.

## Limitations

Please read these before believing any number.

1. **Survivorship bias.** The bundled universe is today's large caps. Stocks that were delisted, acquired or collapsed
   are missing, which flatters long books. The loader also drops tickers with fewer than 1,000 valid days, which removes
   recent IPOs and names that died early. Delisting returns are not modelled (a held name whose price series ends is
   booked at 0% and counted in `missing_return_positions`). Point-in-time index membership data is the fix and costs money.
2. **Simple costs.** 10 bps linear plus borrow. No market impact, no slippage model, fills at the close.
3. **Price data quality.** yfinance adjusted prices are convenient, not institutional. Check outliers before trusting a
   surprising result.
4. **No fundamentals.** Free sources give today's snapshot, not what was known on each historical date, and using it would
   be look-ahead. Version 1 of this project had eight fundamental features that were dead for exactly this reason.
5. **One universe, one horizon, one regime sample.** Nothing here shows the edge persists.
6. **Do not tune on the results.** The defaults were chosen a priori. If you adjust the config after seeing the
   out-of-sample numbers, those numbers are no longer out-of-sample.

Research software, not investment advice.

## What changed from v1

The first version of this project showed results that did not hold up. Evidence from its own charts and README:

| Symptom in v1 | Likely cause | v2 |
| :-- | :-- | :-- |
| All 8 fundamental features had **exactly zero** SHAP value | Constant or empty columns (typically a single current snapshot, which is also look-ahead) | Removed; point-in-time fundamentals are on the roadmap |
| The top drivers were 60/120-day **volatility**, with higher volatility ranked higher | The model learned "buy risky stocks", which pays in a bull market | Neutral targets, sector-neutral features, volatility is allowed as a feature but cannot be monetised as beta |
| The "long-short" book had a **32.7% max drawdown vs 33.4%** for the market, 24.9% volatility and Sharpe 0.85 vs 0.83 | A truly neutral book cannot have a market-sized drawdown, so it carried large net market exposure | Beta-neutral construction, alpha/beta regression reported, CI on Sharpe |
| IC-IR of 0.07 presented as a "+42%" improvement | Tiny numbers, no confidence intervals | Block-bootstrap CIs and overlap-corrected t-stats |
| Embargo window claimed necessary | Not needed in forward-only walk-forward | Documented why, removed |
| README, `.gitignore` stored as `.txt`; `requirements.txt` missing streamlit, plotly, yfinance; the `src/` pipeline was never committed | Packaging | Proper package, config, tests, CI |

## Configuration and CLI

Everything is in [`config.yaml`](config.yaml) (horizon, folds, model, costs, universe). Highlights:

```bash
python -m quantranker run --placebo          # shuffle training labels: IC must collapse to ~0
python -m quantranker run --refresh          # ignore the price cache
python -m quantranker study --update-readme  # the pre-planned 8-trial study + holdout (long; downloads ~390 tickers)
python -m quantranker study --synthetic      # offline smoke test of the study machinery
python -m quantranker study --readme-only    # re-render the README study block from study/study.json
python -m quantranker stress --update-readme # crisis episodes, tail periods, volatility regimes
python -m quantranker paper --refresh        # record today's ranking in paper/ledger.csv and settle due books
python -m quantranker validate --out docs/validation
python -m quantranker alert --dry-run        # print the Telegram digest (set TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID to send)
```

Ablations are one line of YAML, e.g. `features: {exclude: [vol_20, vol_60, vol_120]}` to see how much the
volatility features carry. `data.universe: sp500` fetches today's S&P 500 with GICS sectors; a path to a
`ticker,sector` CSV works too.

## Project layout

```
quantranker/
  data.py        prices (yfinance + cache), universe, synthetic markets
  features.py    point-in-time features, sector-neutral cross-sectional ranks
  labels.py      timing convention, neutral targets, model-ready panel
  cv.py          purged expanding walk-forward splitter
  model.py       LambdaRank / regression LightGBM, SHAP importance
  metrics.py     IC, bootstrap CIs, deciles, Sharpe, alpha/beta
  backtest.py    neutral long-short portfolio, turnover, costs
  pipeline.py    end-to-end research run
  study.py       pre-planned multi-trial study, deflation, one-shot holdout
  stress.py      crisis episodes, tail periods and volatility regimes
  paper.py       append-only live paper-trading ledger and settlement
  signals.py     live scoring    alerts.py   Telegram    report.py   figures + README tables
  validation.py  known-answer synthetic worlds
app.py           Streamlit dashboard
tests/           lookahead, purge, metrics, backtest, model, pipeline, CLI
```

## Roadmap

- Point-in-time fundamentals from SEC filings (using filing dates, not period-end dates)
- Point-in-time index membership to remove survivorship bias
- Market-impact cost model and capacity analysis
- A multi-horizon ensemble (single 10- and 21-day horizons are already tested in the study)

Contributions are welcome. Run `make test lint` before opening a pull request.

## License

Apache 2.0. See [LICENSE](LICENSE).
