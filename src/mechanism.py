"""Tests behind the article's mechanism section.
1 Losing years: did other EM currencies fall too? (global vs Brazil-specific)
2 Trade vs financial channel by month (commercial = total minus the four financial lines)
3 Carry: does the window gain scale with the Selic-Fed funds gap, or with carry per unit of volatility?
4 Carry per unit of volatility: real vs peso vs rand, each December since 2006 and now
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from common import RAW, TABLES, ptax, fred, bcb_csv, window_change, value_on_or_before, FIRST_YEAR, LAST_YEAR


def selic() -> pd.Series:
    df = pd.concat(pd.DataFrame(json.load(open(f))) for f in sorted(RAW.glob("selic_*.json")))
    s = pd.Series(df["valor"].astype(float).values, index=pd.to_datetime(df["data"], dayfirst=True))
    return s.sort_index()[~s.sort_index().index.duplicated()]


def realized_vol(s, end, days=63):
    w = np.log(s[s.index <= end]).diff().dropna().iloc[-days:]
    return w.std() * np.sqrt(252) * 100


def main():
    out = []
    # 1 ---------------------------------------------------------------
    P = pd.read_csv(TABLES / "peers_window.csv", index_col=0)
    W = pd.read_csv(TABLES / "window_by_year.csv", index_col=0)
    losers = W.index[W.window_pct < 0]
    L = P.loc[[y for y in losers if y in P.index]].copy()
    L["type"] = np.where(L["EM currencies (Fed index)"] <= -1.0, "EM-wide", "Brazil-specific")
    L.round(2).to_csv(TABLES / "losing_years_classified.csv")
    out.append("1) Losing years (window % change vs USD; EM index <= -1% counted as EM-wide):\n" + L.round(2).to_string())

    # 2 ---------------------------------------------------------------
    tot = bcb_csv("bcb_sgs_11042_flow_total_monthly.csv")
    fin = sum(bcb_csv(f) for f in ["bcb_sgs_29561_fin_services.csv", "bcb_sgs_29562_fin_income.csv",
                                   "bcb_sgs_29563_fin_domestic_capital.csv", "bcb_sgs_29564_fin_foreign_capital.csv"])
    df = pd.DataFrame({"total": tot, "financial": fin}).dropna()
    df = df[(df.index >= "2011-01-01") & (df.index < "2026-01-01")]
    df["trade (commercial)"] = df.total - df.financial
    m = df.groupby(df.index.month).mean() / 1000
    m.index = [pd.Timestamp(2001, i, 1).strftime("%b") for i in m.index]
    m.round(3).to_csv(TABLES / "trade_vs_financial_by_month.csv")
    out.append("\n2) Average monthly flow, US$bn, 2011-2025:\n" + m.loc[["Oct", "Nov", "Dec", "Jan", "Feb"]].round(2).to_string())

    # 3 ---------------------------------------------------------------
    s, se, ff = ptax(), selic(), fred("DFF")
    rows = []
    for y in range(FIRST_YEAR, LAST_YEAR + 1):
        d = pd.Timestamp(y, 12, 18)
        gap = value_on_or_before(se, d) - value_on_or_before(ff, d)
        vol = realized_vol(s, d)
        rows.append({"entry_year": y, "selic": value_on_or_before(se, d), "fed_funds": value_on_or_before(ff, d),
                     "gap_pp": gap, "realized_vol_3m": vol, "carry_to_vol": gap / vol, "window_pct": window_change(s, y)})
    C = pd.DataFrame(rows).set_index("entry_year")
    C.round(3).to_csv(TABLES / "carry_by_year.csv")
    out.append("\n3) Does the window gain scale with carry? (n=%d)" % len(C))
    for col in ["gap_pp", "carry_to_vol"]:
        r, p = stats.pearsonr(C[col], C.window_pct); rho, _ = stats.spearmanr(C[col], C.window_pct)
        out.append(f"   {col:13s} corr {r:+.2f} (p={p:.2f}), rank corr {rho:+.2f}")
    hi = C.gap_pp >= C.gap_pp.median()
    out.append(f"   Wider-gap half: mean {C[hi].window_pct.mean():+.2f}%, wins {(C[hi].window_pct > 0).mean():.0%} | "
               f"narrower half: mean {C[~hi].window_pct.mean():+.2f}%, wins {(C[~hi].window_pct > 0).mean():.0%}")

    # 4 ---------------------------------------------------------------
    peers = {"Brazilian real": (s, se), "Mexican peso": (fred("DEXMXUS"), fred("IR3TIB01MXM156N")),
             "South African rand": (fred("DEXSFUS"), fred("IR3TIB01ZAM156N"))}
    rows = []
    for y in range(2006, LAST_YEAR + 1):
        d = pd.Timestamp(y, 12, 18)
        for k, (fx, rate) in peers.items():
            carry = value_on_or_before(rate, d) - value_on_or_before(ff, d)
            rows.append({"year": y, "currency": k, "carry_pp": carry, "vol": realized_vol(fx, d), "ratio": carry / realized_vol(fx, d)})
    K = pd.DataFrame(rows)
    avg = K.groupby("currency")[["carry_pp", "vol", "ratio"]].mean()
    now = {}
    for k, (fx, rate) in peers.items():
        c = value_on_or_before(rate, "2026-12-02") - value_on_or_before(ff, "2026-12-02")
        v = realized_vol(fx, "2026-12-02")
        now[k] = {"carry_pp_now": c, "vol_3m_now": v, "ratio_now": c / v}
    avg = avg.join(pd.DataFrame(now).T)
    avg.round(3).to_csv(TABLES / "carry_to_vol_peers.csv")
    out.append("\n4) Carry over Fed funds per unit of 3-month realised vol, each 18 Dec 2006-2025, and now "
               "(peso and rand use the OECD 3-month rate; latest is October 2026):\n" + avg.round(2).to_string())
    out.append(f"   Real's ratio was highest of the three in {(K.loc[K.groupby('year').ratio.idxmax()].currency == 'Brazilian real').mean():.0%} of years")

    text = "\n".join(out); (TABLES / "summary_mechanism.txt").write_text(text); print(text)


if __name__ == "__main__":
    main()
