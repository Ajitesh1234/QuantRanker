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
_Not generated yet._ Run `python -m quantranker run --update-readme` and this block is replaced by tables and
charts computed from **your** run: IC with confidence intervals, decile returns, net-of-cost long-short
statistics, alpha/beta, and feature importance. Nothing in this section is ever typed by hand.
<!-- RESULTS:END -->

> The universe is today's large-cap stocks, which builds in **survivorship bias**, and costs are linear.
> Absolute numbers are optimistic. Read the *differences between rows*, which share data and costs.
> See [Limitations](#limitations).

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

The 53 tests also pin down: purge arithmetic, turnover/cost accounting, beta-neutral weights, sector balance,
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
  signals.py     live scoring    alerts.py   Telegram    report.py   figures + README tables
  validation.py  known-answer synthetic worlds
app.py           Streamlit dashboard
tests/           lookahead, purge, metrics, backtest, model, pipeline, CLI
```

## Roadmap

- Point-in-time fundamentals from SEC filings (using filing dates, not period-end dates)
- Point-in-time index membership to remove survivorship bias
- Market-impact cost model and capacity analysis
- Longer/shorter horizons and a multi-horizon ensemble

Contributions are welcome. Run `make test lint` before opening a pull request.

## License

Apache 2.0. See [LICENSE](LICENSE).
