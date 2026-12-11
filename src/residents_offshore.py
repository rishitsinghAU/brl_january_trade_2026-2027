"""Test 28 (9 Dec 2026): Brazilian residents' offshore assets as a source of dollar demand or supply.

Stocks: BCB international investment position, residents' assets (SGS 24016, 24019, 24028, 24012), quarterly.
Flows: BoP net acquisition of foreign assets by residents (SGS 22909, 22915, 22984; + = money going abroad),
and the FX-market cash series for Brazilian residents' capital (SGS 29563; - = outflow).
Output: outputs/tables/summary_residents_offshore.txt
"""
import pandas as pd
from scipy import stats
from common import RAW, TABLES, bcb_csv, ptax, window_change


def ld(code, name):
    d = pd.read_json(RAW / f"bcb_sgs_{code}_{name}.json")
    return pd.Series(d.valor.astype(float).values, index=pd.to_datetime(d.data, dayfirst=True)).sort_index() / 1000


def main():
    out = []
    S = pd.DataFrame({k: ld(c, k) for c, k in [(24016, "iip_assets_portfolio_equity"), (24019, "iip_assets_portfolio_debt"),
                                                (24028, "iip_assets_currency_deposits"), (24012, "iip_assets_direct_investment")]})
    liq = S.iloc[:, :3].sum(axis=1)
    out.append("TEST 28  Residents' offshore assets (US$bn)")
    out.append(f"  Latest quarter {S.index[-1].date()}: equity {S.iloc[-1, 0]:.1f}, debt {S.iloc[-1, 1]:.1f}, deposits {S.iloc[-1, 2]:.1f} "
               f"-> liquid pool {liq.iloc[-1]:.0f} (two years earlier {liq.iloc[-9]:.0f}); direct investment abroad {S.iloc[-1, 3]:.0f}")
    F = pd.DataFrame({k: ld(c, k) for c, k in [(22909, "bop_res_portfolio_equity_assets_net"), (22915, "bop_res_portfolio_debt_assets_net"),
                                                (22984, "bop_res_deposits_abroad_other_sectors_net")]})
    F["liq"] = F.sum(axis=1); F["y"], F["m"] = F.index.year, F.index.month
    a = F[F.m <= 10].groupby("y").liq.sum()
    out.append("  Liquid non-bank outflow, Jan-Oct: " + ", ".join(f"{y}: {a[y]:+.1f}" for y in range(2018, 2027)))
    out.append("  2026 monthly: " + ", ".join(f"{d:%b} {v:+.1f}" for d, v in F.loc["2026", "liq"].items()))
    sea = F[(F.y >= 2011) & (F.y <= 2025)].groupby("m").liq.mean()
    out.append("  Average by month 2011-2025: " + ", ".join(f"{m}: {v:+.2f}" for m, v in sea.items()))
    D = (bcb_csv("bcb_sgs_29563_fin_domestic_capital.csv") / 1000).to_frame("v"); D["y"], D["m"] = D.index.year, D.index.month
    b = D[D.m <= 10].groupby("y").v.sum()
    out.append("  FX-market residents' capital (cash), Jan-Oct: " + ", ".join(f"{y}: {b[y]:+.1f}" for y in range(2018, 2027)))
    out.append("  2026 monthly: " + ", ".join(f"{d:%b} {v:+.1f}" for d, v in D.loc["2026", "v"].items()))
    s = ptax(); W = pd.Series({y: window_change(s, y) for y in range(2011, 2026)})
    for lab, mm, yo in (("Sep-Oct", [9, 10], 0), ("December", [12], 0), ("January (same weeks)", [1], 1)):
        x = pd.Series({y: D[(D.y == y + yo) & (D.m.isin(mm))].v.sum() for y in W.index})
        r, p = stats.spearmanr(x, W); out.append(f"  Residents' FX flow in {lab} vs window: rho {r:+.2f} (p {p:.2f})")
    text = "\n".join(out); (TABLES / "summary_residents_offshore.txt").write_text(text); print(text)


if __name__ == "__main__":
    main()
