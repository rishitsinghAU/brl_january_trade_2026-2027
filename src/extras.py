"""Supporting numbers quoted in the article.
1 Realized volatility of USD/BRL inside the trade window each year, vs the 15.4% options price
2 December 2024: how far the dollar rose in the worst recent fiscal month, measured from PTAX
3 Windows that began a new finance minister's term
"""
import numpy as np
import pandas as pd
from common import ptax, fred, real_change, window_change, value_on_or_before, TABLES, ENTRY, EXIT, FIRST_YEAR, LAST_YEAR


def main():
    s = ptax(); out = []
    lr = np.log(s).diff()
    rv = pd.Series({y: lr[(lr.index > pd.Timestamp(y, *ENTRY)) & (lr.index <= pd.Timestamp(y + 1, *EXIT))].std() * np.sqrt(252) * 100
                    for y in range(FIRST_YEAR, LAST_YEAR + 1)})
    rv.round(2).to_csv(TABLES / "realized_vol_window.csv", header=["realized_vol_pct"])
    out.append(f"Realized vol in the window: median {rv.median():.1f}%, mean {rv.mean():.1f}%, "
               f"above 15.4% in {(rv > 15.4).sum()} of {len(rv)} years ({', '.join(str(y) for y in rv[rv > 15.4].index)})")

    nov = value_on_or_before(s, "2024-11-29")
    dec = s[(s.index >= "2024-12-01") & (s.index <= "2024-12-31")]
    out.append(f"Dec 2024: PTAX 29 Nov {nov:.4f}; December high {dec.max():.4f} on {dec.idxmax():%d %b} "
               f"(dollar +{(dec.max() / nov - 1) * 100:.1f}%); 31 Dec {dec.iloc[-1]:.4f} (+{(dec.iloc[-1] / nov - 1) * 100:.1f}%); "
               f"window 18 Dec 2024-27 Jan 2025: real {window_change(s, 2024):+.1f}%")

    brl_long = fred("DEXBZUS")   # FRED noon rate, needed for 2002 (PTAX file starts 2003)
    rows = []
    for y, name in [(2002, "Antonio Palocci (Lula, 1st term)"), (2014, "Joaquim Levy (Dilma, 2nd term)"),
                    (2018, "Paulo Guedes (Bolsonaro)"), (2022, "Fernando Haddad (Lula, 3rd term)")]:
        src = brl_long if y < 2003 else s
        rows.append({"season": f"{y}-{str(y + 1)[2:]}", "new_minister": name, "real_pct": round(window_change(src, y), 2)})
    M = pd.DataFrame(rows); M.to_csv(TABLES / "new_minister_windows.csv", index=False)
    out.append("New-minister windows (real % change, 18 Dec-27 Jan):\n" + M.to_string(index=False))
    text = "\n".join(out); (TABLES / "summary_extras.txt").write_text(text); print(text)


if __name__ == "__main__":
    main()
