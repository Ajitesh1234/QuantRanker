# Live paper-trading record

Every trading day the model ranks the universe using only data available that day, and the ranking is appended to [`ledger.csv`](ledger.csv) before its outcome exists; the git history and the Actions log show when. Books are settled 10 trading days after entry into [`settled.csv`](settled.csv) and never rewritten. Net returns charge a full entry and exit plus borrow on every book (conservative on those terms; spread and impact are not modelled). This is strong evidence against after-the-fact fitting, not cryptographic proof.

**Success criterion, fixed in advance:** on the first 50 independent books (about two years), mean net return per book > 0 with t >= 2, evaluated once. The test has low power, so a failure means "not shown", not "disproved". Anything earlier is noise.

- Days recorded: **8** · books settled: **0** · independent (non-overlapping) books: **0**

**Ranking quality:** 6 of 8 recorded days had a coarse ranking (fewer distinct score levels than 50% of the names, so many names tie and their order is arbitrary): 2026-12-18, 2026-12-23, 2026-12-28, 2026-12-29, 2026-12-30, 2026-12-31. The early-stopped LightGBM can end up with only a few trees. These days stay in the record and in the verdict; they are the shipped model's behaviour.

**Status: no settled books yet.**
