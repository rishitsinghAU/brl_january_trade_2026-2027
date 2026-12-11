"""Test 37: is this year's skew in dollar-option open interest unusual?

Reads B3 BVBG.086.01 price reports (downloaded by hand from B3's Clearing files page) for the first trading
days of December 2023, 2024 and 2025, and repeats the 2026 calculation in options.py: open interest in
commercial-dollar options (DOL, US$50k a contract) and mini-dollar options (WDO, US$10k) for the next January
expiry (month code F) and the February expiry (G), split into out-of-the-money calls (strike above PTAX)
and puts (strike below PTAX). Ticker format: DOL + month code + 2-digit year + C/P + strike x 1000.
"""
import glob
import re
import sys
import pandas as pd
from common import RAW, TABLES, ptax

SIZE = {"DOL": 0.05, "WDO": 0.01}           # US$ millions per contract
PAT = re.compile(r"<TckrSymb>((DOL|WDO)([FG])(\d\d)([CP])(\d{6}))</TckrSymb>.*?<OpnIntrst>(\d+)</OpnIntrst>", re.S)


def parse(path, yy_jan):
    txt = open(path, encoding="utf-8-sig").read()
    rows = []
    for m in PAT.finditer(txt):
        tick, ct, mon, yy, cp, k, oi = m.groups()
        if "<TckrSymb>" in txt[m.start() + 10:m.start(7)]:    # guard: OpnIntrst must belong to this ticker
            continue
        if int(yy) != yy_jan:
            continue
        rows.append({"contract": ct, "expiry": "Jan" if mon == "F" else "Feb", "type": "call" if cp == "C" else "put",
                     "strike": int(k) / 1000, "oi": int(oi), "usd_m": int(oi) * SIZE[ct]})
    return pd.DataFrame(rows)


def main(folders):
    s = ptax()
    out, rows = [], []
    for folder in folders:
        files = sorted(glob.glob(f"{folder}/*.xml"))
        path = files[-1]                                    # latest of the day's versions
        date = pd.Timestamp(re.search(r"BV000328(\d{8})", path).group(1))
        spot = float(s.asof(date))
        df = parse(path, (date.year + 1) % 100)
        for exp in ["Jan", "Feb"]:
            d = df[df.expiry == exp]
            c = d[(d.type == "call") & (d.strike > spot)].usd_m.sum()
            p = d[(d.type == "put") & (d.strike < spot)].usd_m.sum()
            ca, pa = d[d.type == "call"].usd_m.sum(), d[d.type == "put"].usd_m.sum()
            rows.append({"date": date.date(), "ptax": spot, "expiry": exp, "otm_calls_usd_m": c, "otm_puts_usd_m": p,
                         "otm_ratio": c / p if p else float("nan"), "all_calls_usd_m": ca, "all_puts_usd_m": pa,
                         "all_ratio": ca / pa if pa else float("nan")})
    R = pd.DataFrame(rows)
    R.round(2).to_csv(TABLES / "option_oi_history.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
