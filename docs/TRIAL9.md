# Trial 9: a fixed number of trees (pre-registered 2026-12-17)

**Why.** The live paper ledger recorded a degenerate ranking on 2026-12-16: only 6 distinct score levels across
112 names, with all 26 long and short positions inside tied groups (the order inside a tie is arbitrary, in
practice alphabetical). The cause is early stopping on a short, noisy validation slice, which can end a model
after a handful of trees. The same thing happened in folds 3 to 6 of the first real backtest (3 to 13 trees), so part
of the original null result may reflect near-empty models rather than the absence of signal.

**The single change.** `model.fixed_trees: 200` in [`config_shadow.yaml`](../config_shadow.yaml): train exactly 200 trees
(learning rate 0.03, 15 leaves, 300 minimum samples per leaf, all unchanged) on all training rows, with no
early stopping. The number 200 was fixed once, before any result, as half of the existing cap of 400 trees. It will not be
tuned. Everything else, including the portfolio construction and costs, is identical to the main configuration.

**How it is judged.**
1. *Development backtest, one run, counted as trial 9.* `python -m quantranker run --config config_shadow.yaml
   --out results_fixed200` (without `--update-readme`). Compare its median net Sharpe across rebalance phases with
   the 8 trials in `study/study.md`. With 9 trials the luck bar rises slightly, and it is reported as such. The
   one-shot holdout is already used and is **not** touched.
2. *Forward shadow ledger.* The GitHub Action records both models every day: `paper/` (current model, unchanged) and
   `paper_shadow/` (this model), from the same prices. Both are judged by the same pre-declared rule (first 50
   independent books, mean net return above zero with t >= 2). The head-to-head difference is informational.

**What would not count as evidence.** Any other tree count, any further tweak after seeing results, or any
reading of the development run as proof. The development run only decides whether the idea is plausible; the forward ledger
is the test.
