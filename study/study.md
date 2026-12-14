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
