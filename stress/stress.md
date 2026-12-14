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
