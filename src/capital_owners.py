"""Tests 22-26 (8 Dec 2026): who moves the money around year-end.

22  Profit remittances split by investor type (direct vs portfolio), and the 2026 retention signal
23  Exporter conversion: trade surplus vs net commercial FX flow, by month; ACC export-finance seasonality
24  Foreign portfolio flows into local debt and equities, by month
25  Central bank dollar sales with repurchase (line auctions): timing and cut-off rate vs Fed funds
26  (desk research, no code) Petrobras and Vale dollar maturities in the window

Output: outputs/tables/summary_capital_owners.txt. Units: US$ billion unless stated.
BCB balance-of-payments series are on an accrual basis (dividends recorded when declared);
the FX-flow series are cash through the FX market.
"""
import pandas as pd
from scipy import stats
from common import RAW, TABLES, bcb_csv, fred, ptax, window_change, value_on_or_before


def sgs_json(code, name):
    d = pd.read_json(RAW / f"bcb_sgs_{code}_{name}.json")
    return pd.Series(d.valor.astype(float).values, index=pd.to_datetime(d.data, dayfirst=True)).sort_index() / 1000


def by_month(s):
    f = s.to_frame("v"); f["y"], f["m"] = f.index.year, f.index.month
    return f


def main():
    out = []
    s = ptax()
    win = pd.Series({y: window_change(s, y) for y in range(2011, 2026)})

    # ---- 22 ----
    D, P = sgs_json(22814, "bop_direct_divs_remitted"), sgs_json(22826, "bop_portfolio_divs_paid")
    R = sgs_json(22817, "bop_reinvested_earnings")
    df = pd.DataFrame({"direct": D, "portfolio": P}); df["y"], df["m"] = df.index.year, df.index.month
    ann = df.groupby("y")[["direct", "portfolio"]].sum()
    dec = df[df.m == 12].set_index("y")[["direct", "portfolio"]]
    sh = (dec / ann).loc[2011:2024]
    ytd = df[df.m <= 10].groupby("y")[["direct", "portfolio"]].sum()
    rr = by_month(R); rytd = rr[rr.m <= 10].groupby("y").v.sum()
    out.append("TEST 22  Profit remittances by investor type (BoP, accrual)")
    out.append(f"  December share of the year, median 2011-2024: direct {sh.direct.median():.0%}, portfolio {sh.portfolio.median():.0%}")
    out.append(f"  December 2025: direct {dec.loc[2025, 'direct']:.1f}, portfolio {dec.loc[2025, 'portfolio']:.1f}; "
               f"reinvested earnings in Dec 2025 {R['2025-12'].iloc[0]:+.1f} (negative = dividends declared above profits)")
    out.append(f"  2025 full year: direct {ann.loc[2025, 'direct']:.1f}, portfolio {ann.loc[2025, 'portfolio']:.1f}")
    base = ytd.loc[2022:2024].mean()
    out.append(f"  Jan-Oct 2026: direct {ytd.loc[2026, 'direct']:.1f} (2022-24 avg {base.direct:.1f}), portfolio {ytd.loc[2026, 'portfolio']:.1f} (avg {base.portfolio:.1f})")
    out.append(f"  Reinvested earnings Jan-Oct: 2026 {rytd.loc[2026]:.1f} vs 2022-24 avg {rytd.loc[2022:2024].mean():.1f} (record retention)")
    fxinc = by_month(bcb_csv("bcb_sgs_29562_fin_income.csv") / 1000)
    fxy = -fxinc[fxinc.m <= 10].groupby("y").v.sum()
    gap = fxy - (ytd.direct + ytd.portfolio)
    out.append("  Cash income via FX market minus accrued dividends, Jan-Oct (interest and other income included in cash): "
               + ", ".join(f"{y}: {gap.get(y):+.1f}" for y in range(2021, 2027)))

    # ---- 23 ----
    tb = sgs_json(22707, "bop_trade_balance")
    tot = bcb_csv("bcb_sgs_11042_flow_total_monthly.csv") / 1000
    fin = sum(bcb_csv(f) for f in ["bcb_sgs_29561_fin_services.csv", "bcb_sgs_29562_fin_income.csv",
                                   "bcb_sgs_29563_fin_domestic_capital.csv", "bcb_sgs_29564_fin_foreign_capital.csv"]) / 1000
    c = pd.DataFrame({"tb": tb, "com": (tot - fin)}).dropna(); c["gap"] = c.tb - c.com
    c["y"], c["m"] = c.index.year, c.index.month
    h = c[(c.y >= 2011) & (c.y <= 2025)].groupby("m")[["tb", "com", "gap"]].mean()
    out.append("\nTEST 23  Exporter conversion (gap = trade surplus minus net commercial FX; positive = not yet converted)")
    out.append("  Avg gap by month 2011-2025: " + ", ".join(f"{m}: {v:+.1f}" for m, v in h.gap.items()))
    out.append(f"  Jan avg: trade balance {h.loc[1, 'tb']:+.1f}, commercial FX {h.loc[1, 'com']:+.1f}; Mar-May commercial FX avg {h.loc[3:5, 'com'].mean():+.1f}")
    a = c.groupby("y").gap.sum()
    out.append(f"  Annual gap: 2021 {a[2021]:+.1f}, 2022 {a[2022]:+.1f}, 2023 {a[2023]:+.1f}, 2024 {a[2024]:+.1f}, 2025 {a[2025]:+.1f}, Jan-Oct 2026 {a[2026]:+.1f}")
    out.append(f"  2026: Sep gap {c.loc['2026-09', 'gap'].iloc[0]:+.1f}, Oct gap {c.loc['2026-10', 'gap'].iloc[0]:+.1f}")
    g = pd.DataFrame({"dec_gap": [c[(c.y == y) & (c.m == 12)].gap.sum() for y in win.index], "W": win.values}, index=win.index)
    rho, p = stats.spearmanr(g.dec_gap, g.W)
    out.append(f"  December gap vs window result: rho {rho:+.2f} (p {p:.2f})")
    acc = by_month(sgs_json(20657, "acc_new_loans"))
    t = acc[(acc.y >= 2012) & (acc.y <= 2025)].pivot_table(index="y", columns="m", values="v")
    seas = t.div(t.mean(axis=1), axis=0).median()
    out.append("  ACC new export-finance loans, month / yearly average (median 2012-25): Nov {:.2f}, Dec {:.2f}, Jan {:.2f}, Mar {:.2f}, Apr {:.2f}".format(seas[11], seas[12], seas[1], seas[3], seas[4]))

    # ---- 24 ----
    pf = pd.DataFrame({"debt": sgs_json(22942, "bop_portfolio_local_debt_net"), "eq": sgs_json(22927, "bop_portfolio_equity_net")})
    pf["y"], pf["m"] = pf.index.year, pf.index.month
    hh = pf[(pf.y >= 2011) & (pf.y <= 2025)]
    mm = hh.groupby("m")[["debt", "eq"]].mean()
    out.append("\nTEST 24  Foreign net purchases of locally traded debt and of equities (BoP)")
    out.append("  Avg local debt by month 2011-2025: " + ", ".join(f"{m}: {v:+.2f}" for m, v in mm.debt.items()))
    out.append("  Avg equities by month 2011-2025:   " + ", ".join(f"{m}: {v:+.2f}" for m, v in mm["eq"].items()))
    out.append(f"  Years with local-debt inflow: January {(hh[hh.m == 1].debt > 0).mean():.0%}, December {(hh[hh.m == 12].debt > 0).mean():.0%} (n={hh[hh.m == 1].shape[0]})")
    out.append(f"  2026: Jan debt {pf.loc['2026-01', 'debt'].iloc[0]:+.1f}, Oct debt {pf.loc['2026-10', 'debt'].iloc[0]:+.1f}, Oct equities {pf.loc['2026-10', 'eq'].iloc[0]:+.1f}")
    jd = pd.Series({y: pf[(pf.y == y + 1) & (pf.m == 1)].debt.sum() for y in win.index})
    rho, p = stats.spearmanr(jd, win)
    out.append(f"  January local-debt inflow vs window: rho {rho:+.2f} (p {p:.2f}); same weeks as the trade, so it describes the move")

    # ---- 25 ----
    A = pd.read_csv(RAW / "bcb_fx_interventions_history.csv", encoding="utf-8-sig", dtype=str)
    for col in ["Volume USD Aceito", "Taxa de Corte"]:
        A[col] = pd.to_numeric(A[col].str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    A["Data"] = pd.to_datetime(A["Data"]); A["y"], A["m"] = A.Data.dt.year, A.Data.dt.month
    L = A[A.Instrumento == "Venda com Recompra"]
    vol = L.groupby("m")["Volume USD Aceito"].sum() / 1e9
    out.append("\nTEST 25  Central bank dollar sales with repurchase (line auctions), 1999 to Sep 2026")
    out.append(f"  Auctions {len(L)}; December {int((L.m == 12).sum())} of them; volume December {vol[12]:.1f} of {vol.sum():.1f} ({vol[12] / vol.sum():.0%})")
    dff = fred("DFF")
    M = L[(L.y >= 2012) & L["Taxa de Corte"].notna() & (L["Volume USD Aceito"] > 0)].copy()
    M["spread"] = M["Taxa de Corte"] - [value_on_or_before(dff, d) for d in M.Data]
    d12, oth = M[M.m == 12].spread, M[M.m != 12].spread
    out.append(f"  Cut-off rate minus Fed funds, 2012-2026: December median {d12.median():.2f}pp vs other months {oth.median():.2f}pp "
               f"(Mann-Whitney p {stats.mannwhitneyu(d12, oth).pvalue:.3f})")
    pp = pd.DataFrame([(y, M[(M.y == y) & (M.m == 12)].spread.median(), M[(M.y == y) & (M.m != 12)].spread.median())
                       for y in sorted(M.y.unique())], columns=["y", "dec", "oth"]).dropna()
    out.append(f"  Same-year comparison: December higher in {int((pp.dec > pp.oth).sum())} of {len(pp)} years (tenor differs across auctions)")

    out.append("\nTEST 26  Petrobras redeemed its 7.375% notes due January 2027 on 26 June 2026 and its 5.999% notes due"
               " January 2028 on 25 September 2026; Vale redeemed its 2026 notes in July. No large dollar bond maturity"
               " of either falls inside the window (company releases; desk research).")
    text = "\n".join(out)
    (TABLES / "summary_capital_owners.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
