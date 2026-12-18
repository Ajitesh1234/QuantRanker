# ruff: noqa: E501
"""Show which XBRL tags a company actually uses for earnings, cash flow and share counts (needs network + SEC_USER_AGENT).

Usage:  python probe_sec.py GOOGL ABBV > probe.txt
For every CIK of the ticker (the current one plus any predecessor in EXTRA_CIKS) it lists each matching tag with how many
facts it has, the first and last filing dates and period ends, and, for share counts, the largest number of different
values reported in one filing (more than 1 means the company reports one value per share class).
"""

import re
import sys

import pandas as pd

from quantranker.edgar import EXTRA_CIKS, FACTS_URL, _get_json, _Throttle, _user_agent, ticker_to_cik

PATTERN = re.compile(r"NetIncome|ProfitLoss|OperatingActivities|Share|EarningsPerShare|IncomeLossFrom|PerShare", re.I)

ua, throttle = _user_agent(), _Throttle()
ciks = ticker_to_cik(ua, throttle)
for tk in [t.upper() for t in sys.argv[1:]]:
    extra = [e if isinstance(e, int) else int(e[0]) for e in EXTRA_CIKS.get(tk, [])]
    for c in ([ciks[tk]] if tk in ciks else []) + extra:
        doc = _get_json(FACTS_URL.format(cik=c), ua, throttle) or {}
        print("=" * 110, f"\n{tk}  CIK {c}  {doc.get('entityName')}")
        rows = []
        for tax, tags in doc.get("facts", {}).items():
            for tag, body in tags.items():
                if not PATTERN.search(tag):
                    continue
                for unit, entries in body.get("units", {}).items():
                    e = pd.DataFrame(entries)
                    if e.empty or "filed" not in e:
                        continue
                    per = e.groupby("accn").size().max() if "accn" in e else 0
                    forms = ",".join(sorted(set(e["form"].astype(str)))[:4]) if "form" in e else ""
                    rows.append((e["filed"].min(), tax, tag, unit, len(e), e["filed"].max(), str(e["end"].min()), str(e["end"].max()), per, forms))
        out = pd.DataFrame(rows, columns=["first_filed", "tax", "tag", "unit", "n", "last_filed", "first_end", "last_end", "max_per_filing", "forms"])
        print(out.sort_values("first_filed").to_string(index=False) if len(out) else "  nothing matched")
