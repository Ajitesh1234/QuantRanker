# Company fundamentals from SEC EDGAR (opt-in)

Price-only features have produced no reliable signal (see the study and stress sections of the README).
This adds *new information*: accounting data, free from the SEC, stamped with the date each number was filed.

**One-time setup (Windows cmd).** The SEC requires every client to identify itself:

    set SEC_USER_AGENT=Your Name your.email@example.com
    python -m quantranker fundamentals --refresh --ic

The first run downloads about 113 company filings plus Yahoo split data and takes several minutes; later runs
use the cache in `data/cache/edgar/`. It prints (1) the share of tickers with each feature by year,
(2) a spot-check table of market value and trailing earnings for well-known companies, and (3) a descriptive
single-factor IC table. **Read (1) and (2) before trusting anything:** if Apple's or Microsoft's market value
looks wrong, stop and report it.

**Then the two pre-registered development runs** (see [STUDY2.md](STUDY2.md); run each once, no tuning):

    python -m quantranker run --config config_fund.yaml --out results_demo\fund10
    python -m quantranker run --config config_fund63.yaml --out results_demo\fund63

**Point-in-time rules, each covered by tests:** a figure is usable the day after its filing; restatements count
only from when they were filed; trailing-twelve-month numbers are rebuilt from what was filed at the time; market
value uses the unadjusted price and the share count as reported, linked by splits, so future dividends never leak
into past valuation ratios; missing data becomes a neutral rank, never a guess.

**For the forward ledger** (`paper_fund/`), add a GitHub repository secret `SEC_USER_AGENT` with the same
`Your Name your.email@example.com` value (Settings > Secrets and variables > Actions > New repository secret).
