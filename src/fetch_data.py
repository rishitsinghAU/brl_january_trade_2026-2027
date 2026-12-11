"""Refresh the public data. The repo ships a dated snapshot (to 2 Dec 2026), so this is optional.

Downloads automatically:
  - BCB SGS series 1 (USD/BRL PTAX, daily) in 10-year chunks (the API limit)
  - FRED: DTWEXBGS, DTWEXEMEGS, DEXMXUS, DEXSFUS, DEXBZUS, DGS10, DGS30, DTB4WK, DTB3, DTB6

Manual downloads (see README):
  - BCB SGS 11042, 13961, 21195, 29561-29564 (FX flow statistics) as CSV from
    https://www3.bcb.gov.br/sgspub  -> save into data/raw/ with the names used in flows.py
  - B3 Daily Bulletin (Boletim Diário), section 03-4, for the option open interest
"""
import json
import urllib.request
from datetime import date
from common import RAW

BCB = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{n}/dados?formato=json&dataInicial={a}&dataFinal={b}"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}"


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main():
    today = date.today().strftime("%d/%m/%Y")
    for start, end, tag in [("01/01/2003", "31/12/2012", "2003"), ("01/01/2013", "31/12/2022", "2013"),
                            ("01/01/2023", today, "2023")]:
        data = json.loads(get(BCB.format(n=1, a=start, b=end)))
        (RAW / f"ptax_{tag}.json").write_text(json.dumps(data))
        print(f"PTAX {tag}: {len(data)} days, last {data[-1]}")
    for s in ["DTWEXBGS", "DTWEXEMEGS", "DEXMXUS", "DEXSFUS", "DEXBZUS", "DGS10", "DGS30", "DTB4WK", "DTB3", "DTB6"]:
        (RAW / f"{s}.csv").write_bytes(get(FRED.format(s=s)))
        print(f"FRED {s}: ok")


if __name__ == "__main__":
    main()
