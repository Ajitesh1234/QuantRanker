# Live paper-trading record

Every trading day the model ranks the universe using only data available that day, and the ranking is appended to [`ledger.csv`](ledger.csv) before its outcome exists; the git history and the Actions log show when. Books are settled 10 trading days after entry into [`settled.csv`](settled.csv) and never rewritten. Net returns charge a full entry and exit plus borrow on every book (conservative on those terms; spread and impact are not modelled). This is strong evidence against after-the-fact fitting, not cryptographic proof.

**Success criterion, fixed in advance:** on the first 50 independent books (about two years), mean net return per book > 0 with t >= 2, evaluated once. The test has low power, so a failure means "not shown", not "disproved". Anything earlier is noise.

- Days recorded: **10** · books settled: **1** · independent (non-overlapping) books: **1**
- First / last signal date: 2026-12-11 / 2026-12-11
- Mean return per book: gross -8.4 bps, net -23.9 bps (independent books: net -23.9 bps, t = nan)
- Hit rate (independent books): 0% · worst book: -0.24%
- Mean rank IC vs realised return: 0.0751 (independent t = nan)
- Compounded over independent books: strategy -0.24% vs equal-weight universe 4.81%
- Held positions with no exit price (booked at 0%): 0

**Pre-declared variants** (same stored ranking, independent books, informational only; they are not the success criterion). Long-only returns include the market, so judge them by *excess* over the equal-weight universe.

| Variant | Mean net per book (bps) | Mean excess vs universe (bps) | t |
| :-- | --: | --: | --: |
| Long-only, top 10% | 416.6 | -64.2 | nan (excess) |
| Long-short, top/bottom 20% | 8.0 | n/a | nan (net) |

**Ranking quality:** 5 of 10 recorded days had a coarse ranking (fewer distinct score levels than 50% of the names, so many names tie and their order is arbitrary): 2026-12-16, 2026-12-17, 2026-12-24, 2026-12-28, 2026-12-29. The early-stopped LightGBM can end up with only a few trees. These days stay in the record and in the verdict; they are the shipped model's behaviour.

**Status: too early: 1 of 50 independent books needed before this means anything.**
