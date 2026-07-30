# Cross-Sectional Learning-to-Rank Stock Selection Engine

An institutional-grade systematic stock selection framework built using LightGBM `lambdarank` and Purged Walk-Forward Cross-Validation. This project shifts away from standard point-price or return prediction in favor of learning cross-sectional relative rankings of equities per trading date.

---

## ⚠️ Quantitative Rigor & Bias Mitigations

In quantitative finance, backtest performance is meaningless if the methodology leaks future information or ignores operational frictions. This pipeline explicitly addresses the three primary failure modes in algorithmic model development:

### 1. Lookahead Bias
* **Point-in-Time Alignment:** Features are constructed strictly using information available as of the market close on date $t$.
* **Target Isolation:** The target label is defined as the forward 10-day return relative to close price $t$. Targets are shifted strictly forward in time and are never used inside any feature engineering calculation.

### 2. Cross-Validation Leakage & Autocorrelation
* **Target Overlap:** Because the target horizon is 10 trading days, consecutive daily observations share up to 9 days of overlapping returns. Standard K-Fold CV or random splitting creates severe out-of-sample leakage.
* **Purged & Embargoed Splitter (`PurgedWalkForwardSplit`):** 
  * **Purge Window (10 days):** A 10-day gap is strictly enforced between the end of each training split and the start of the corresponding test split, completely removing overlapping labels.
  * **Embargo Window (10 days):** A 10-day buffer is applied after test splits to prevent post-test serial correlation from leaking into subsequent expanding training folds.
  * **Expanding Walk-Forward:** Models are evaluated exclusively on future, unseen time windows (never evaluated on training periods).

### 3. Frictions & Turnover Modeling
* **Rebalance Frequency:** Portfolio rebalancing occurs strictly on 10-day intervals, directly matching the model's prediction horizon.
* **Turnover-Based Costs:** Rebalances incur a 10 basis point (0.10%) transaction cost per one-way trade applied directly to incremental turnover (paying fees only on name entries/exits, not on held positions).

---

## 🎯 Problem Framing: Why Learning-to-Rank?

Predicting absolute point stock returns is notoriously noisy due to macro regime shifts and persistent market drift. Portfolio managers rarely care about absolute returns; they care about **relative performance across the asset universe on a given day**.

By framing stock selection as a **Learning-to-Rank (LTR)** problem:
1. Every trading date is treated as an independent ranking group.
2. Raw continuous 10-day forward returns are converted into cross-sectional percentile ranks $[0.0, 1.0]$ and discretized into relevance grades.
3. LightGBM optimizes a `lambdarank` objective (NDCG), focusing explicitly on placing top-performing equities at the top of the cross-sectional stack.

---

## 📊 Empirical Results Summary

The model was evaluated out-of-sample across a 5-fold purged expanding window spanning 2018–2024 against a cross-sectional 12-1 Month Momentum baseline and an Equal-Weighted Universe Benchmark.

### Signal Performance (Phase 5)

| Metric | LightGBM LambdaRank | 12-1M Momentum Baseline | Relative Improvement |
| :--- | :---: | :---: | :---: |
| **Mean Daily IC** | **0.0143** | 0.0112 | **+27.7%** |
| **Daily IC Std** | **0.2031** | 0.2278 | -10.8% |
| **IC-IR (Mean / Std)** | **0.0702** | 0.0494 | **+42.1%** |
| **10-1 Decile Spread (10D)** | **0.78%** | 0.13% | **+500 bps** |

### Portfolio Backtest Performance (Phase 6 - Net of 10 bps Frictions)

| Metric | Long-Short Strategy (Net) | Benchmark (Universe EW) |
| :--- | :---: | :---: |
| **Total Cumulative Return** | **248.07%** | 183.16% |
| **Annualized Return (CAGR)** | **19.67%** | 16.17% |
| **Annualized Volatility** | 24.88% | **20.92%** |
| **Sharpe Ratio** | **0.85** | 0.83 |
| **Maximum Drawdown** | **32.73%** | 33.41% |
| **Calmar Ratio** | **0.60** | 0.48 |
| **Avg Period Turnover** | **133.69%** | N/A |

---

## ⚡ Honest Limitations & Known Constraints

While the pipeline follows strict quantitative standards, the following production limitations are acknowledged:

1. **Survivorship Bias:** The underlying dataset relies on historical price histories of currently listed S&P 500 components. Delisted names, bankruptcies, and historical index constituents are omitted, which inflates absolute long-only performance.
2. **Fundamental Filing Date Approximations:** Quarterly fundamental metrics assume quarterly availability boundaries without accounting for exact SEC 10-Q/10-K timestamp publication delays.
3. **Linear Transaction Cost Assumptions:** The backtest applies a static 10 bps cost per trade. It does not model nonlinear market impact (e.g., square-root law volume impact) or bid-ask spread widening during high-volatility regimes.
4. **Decile Monotonicity Noise:** Mid-tier deciles (Deciles 4 through 7) display cross-sectional ranking noise. The strategy relies on extreme decile dispersion (Decile 10 vs. Decile 1) rather than fine-grained linear ranking across middle-tier names.

---

## 🛠️ Quick Start & Execution Order

To reproduce the pipeline end-to-end:

```bash
# Clone Repository
git clone [https://github.com/your-username/quant-cross-sectional-ranker.git](https://github.com/your-username/quant-cross-sectional-ranker.git)
cd quant-cross-sectional-ranker

# Install Dependencies
pip install -r requirements.txt

# Step 1: Feature Engineering & Preprocessing
python src/feature_engineering.py

# Step 2: Validate Purged Walk-Forward Cross-Validation Splitter
python src/cv_splitter.py

# Step 3: Train Learning-to-Rank LightGBM Model
python src/train_model.py

# Step 4: Evaluate Out-of-Sample IC & Deciles
python src/evaluate.py

# Step 5: Execute Long-Short Backtest
python src/backtest.py