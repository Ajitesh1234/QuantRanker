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

## Data-quality fixes made before any Study 2 result existed (2026-12-18)

The first real runs on the 113-name universe exposed data problems, found only through the coverage, spot-check and gap
reports (never through backtest results), and fixed before Trials 10 and 11 were run:

- **Share counts in thousands or millions** (KO) are rescaled when a x1e3/x1e6 move lands back near the previous value.
- **Changed registrations** (XOM, BLK, DIS, GOOGL, LIN, MDT, AVGO): the old CIK's filings are merged, but only if the
  SEC's entity name for that CIK matches the expected company.
- **Tag changes** (ABBV): net income and operating cash flow fall back to the tag a company used earlier, only in
  filings that have none of the main tags. This also lifted `accruals` coverage from 62-73% to 99% in 2014-2017.
- **Missing share totals** (GOOGL, per-class reporting; MO, NOW, SPG, TSLA, "basic and diluted" reporting): the
  "basic and diluted" tag is read, and where a filing still has no usable count it is derived as net income / diluted
  EPS from the same filing. Checked against Alphabet's known market value, within about 2%.

Known limitations: share counts are weighted averages, so they lag buybacks and understate a company's size around
its IPO year; ABBV has no earnings before its 2013 spin-off; companies whose filings carry no share count and no EPS
keep a neutral rank on `ep`, `bp` and `sp`.

## Second batch of predecessor CIKs, with filing-date cutoffs (2026-12-19)

Found by the Study 3 data gate on the full S&P 500 (see [STUDY3.md](STUDY3.md)). `EXTRA_CIKS` entries may now carry a
third item, a date: the old CIK's filings made after it are dropped. Reason: a registrant that was absorbed often keeps
filing as a subsidiary under its old CIK with different figures, which must not overwrite the parent's. Added: APA, APO,
BG, BKR, CI, DD, ETN, EVRG, ICE, MRVL, TPL, VTRS. CIKs and dates come from public records, not from any backtest. The
dates are approximate to within weeks; the effect of a date being off is at most one filing too many or too few.
Known limit: companies with several share classes and no undimensioned share total (for example Visa, Constellation
Brands, Berkshire) cannot get a market value from this data source and are excluded from the Study 3 universe.
