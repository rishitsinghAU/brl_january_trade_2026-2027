"""Tests 30-34: the onshore dollar market, banks' spot positions, price vs flow timing, and option maturities.

30  Onshore dollar rate. Every BCB traditional FX swap auction clears at a "cupom cambial" rate: the
    onshore interest rate on dollars for that tenor (linear, annual, base 360). These cut-offs give a
    market-priced onshore dollar curve on ~6,700 auction days since 2002. Premium = cupom minus the US
    Treasury bill yield of the same tenor (money-market basis). Question: is a contract that spans
    31 December priced at a premium, and is that premium visible weeks before year-end?
31  Line auctions (dollar sales with repurchase) re-benchmarked: cut-off minus same-tenor T-bill
    (replaces the earlier Fed funds comparison, which mixed tenors), and minus the swap cupom of a
    similar tenor set within 5 business days.
32  Banks' spot FX position (SGS 21195, US$m, month-end stock; negative = banks short spot dollars).
33  Does the price move before the cash? Daily real returns vs daily FX flows at leads and lags,
    16 Nov - 15 Feb, 2008-2025.
34  Options aligned to the trade: open interest by expiry, and implied vol vs realised vol measured
    from both PTAX (an average of four intraday polls) and the FRED New York noon rate (a point sample).
"""
import numpy as np
import pandas as pd
from scipy import stats
from common import RAW, PROC, TABLES, ptax, fred, bcb_csv, window_change, FIRST_YEAR, LAST_YEAR

out = []


def load_interventions():
    iv = pd.read_csv(RAW / "bcb_fx_interventions_history.csv", encoding="utf-8-sig")
    for c in ["Volume USD Ofertado", "Volume USD Aceito", "Taxa de Corte"]:
        iv[c] = pd.to_numeric(iv[c].astype(str).str.replace(".", "", regex=False)
                              .str.replace(",", ".", regex=False), errors="coerce")
    iv["Data"] = pd.to_datetime(iv["Data"])
    iv["liq"] = pd.to_datetime(iv["Data de Liquidação"], errors="coerce")
    iv["venc"] = pd.to_datetime(iv["Data de Vencimento"], errors="coerce")
    iv["tenor"] = (iv.venc - iv.liq).dt.days
    return iv


def tbill_curve():
    """US T-bill yields converted from bank-discount to money-market (act/360) basis, by tenor."""
    pts = {28: fred("DTB4WK"), 91: fred("DTB3"), 182: fred("DTB6")}
    mm = {}
    for t, d in pts.items():
        mm[t] = 360 * d / (360 - d / 100 * t)        # d in % -> money-market yield in %
    return pd.DataFrame(mm).sort_index().ffill()


def tbill_at(curve, date, tenor):
    row = curve[curve.index <= date]
    if not len(row):
        return np.nan
    row = row.iloc[-1]
    xs = np.array([28, 91, 182]); ys = row[[28, 91, 182]].values.astype(float)
    if np.isnan(ys[0]):                                # 4-week bill starts 2001
        xs, ys = xs[1:], ys[1:]
    return float(np.interp(tenor, xs, ys))


def spans_yearend(liq, venc):
    return any(liq <= pd.Timestamp(y, 12, 31) < venc for y in range(liq.year, venc.year + 1))


def test30(iv, curve):
    sw = iv[(iv.Instrumento == "Swap Cambial") & (iv.Modalidade == "Tradicional") & iv["Taxa de Corte"].notna()
            & iv.tenor.between(20, 200) & (iv.Data >= "2005-01-01")].copy()
    sw["tbill"] = [tbill_at(curve, d, t) for d, t in zip(sw.Data, sw.tenor)]
    sw["premium"] = sw["Taxa de Corte"] - sw.tbill
    sw["ye"] = [spans_yearend(a, b) for a, b in zip(sw.liq, sw.venc)]
    sw["ym"] = sw.Data.dt.to_period("M")
    sw.to_csv(PROC / "swap_auction_cupom.csv", index=False)

    # Within the same auction month, contracts that span 31 Dec vs those that do not, similar tenor
    rows = []
    for ym, g in sw.groupby("ym"):
        a, b = g[g.ye], g[~g.ye]
        if len(a) and len(b):
            rows.append({"month": str(ym), "m": ym.month, "y": ym.year, "spans": a.premium.median(),
                         "not": b.premium.median(), "diff": a.premium.median() - b.premium.median(),
                         "tenor_spans": a.tenor.median(), "tenor_not": b.tenor.median()})
    D = pd.DataFrame(rows)
    D.round(3).to_csv(TABLES / "cupom_yearend_pairs.csv", index=False)
    t, p = stats.ttest_1samp(D["diff"], 0)
    out.append("30) Onshore dollar rate (BCB swap-auction cupom) minus same-tenor US T-bill, 2005-2026")
    out.append(f"  {len(sw):,} auction tranches, tenor 20-200 days; median premium {sw.premium.median():.2f}pp")
    out.append(f"  Same month, contract spans 31 Dec vs does not: {len(D)} months with both; median difference "
               f"{D['diff'].median():+.2f}pp, mean {D['diff'].mean():+.2f}pp (t {t:.2f}, p {p:.3f}); "
               f"positive in {(D['diff'] > 0).sum()} of {len(D)}")
    for m in [9, 10, 11, 12]:
        s = D[D.m == m]
        if len(s):
            out.append(f"    auctions held in {pd.Timestamp(2001, m, 1):%b}: {len(s)} months, median diff "
                       f"{s['diff'].median():+.2f}pp, positive {(s['diff'] > 0).sum()}/{len(s)}")
    # OLS with month fixed effects and tenor
    X = pd.get_dummies(sw.ym.astype(str), drop_first=True).astype(float)
    X["ye"] = sw.ye.astype(float).values; X["tenor"] = sw.tenor.values / 100; X.insert(0, "c", 1.0)
    y = sw.premium.values
    beta, *_ = np.linalg.lstsq(X.values, y, rcond=None)
    resid = y - X.values @ beta
    XtX_inv = np.linalg.pinv(X.values.T @ X.values)
    meat = (X.values * resid[:, None]).T @ (X.values * resid[:, None])
    se = np.sqrt(np.diag(XtX_inv @ meat @ XtX_inv))
    i = list(X.columns).index("ye")
    out.append(f"  Regression with auction-month fixed effects and tenor: year-end coefficient "
               f"{beta[i]:+.2f}pp (robust se {se[i]:.2f}, n {len(sw):,})")

    # Short-tenor premium by calendar month of auction (timing of scarcity)
    short = sw[sw.tenor <= 100]
    bym = short.groupby(short.Data.dt.month).premium.median()
    out.append("  Short-tenor (<=100 days) premium by month of auction, median pp: " +
               ", ".join(f"{pd.Timestamp(2001, m, 1):%b} {v:.2f}" for m, v in bym.items()))
    # 2026 so far
    s26 = sw[sw.Data >= "2026-09-01"].groupby(["ye"]).premium.median()
    last = sw[sw.Data >= "2026-10-01"][["Data", "tenor", "Taxa de Corte", "tbill", "premium", "ye"]]
    out.append("  Sep-Oct 2026 tranches (last BCB swap auctions in the file): median premium spans 31 Dec "
               f"{s26.get(True, np.nan):.2f}pp, does not {s26.get(False, np.nan):.2f}pp")
    last.assign(Data=last.Data.dt.date).round(3).to_csv(TABLES / "cupom_2026_autumn.csv", index=False)
    return sw


def test31(iv, curve, sw):
    ln = iv[(iv.Instrumento == "Venda com Recompra") & iv["Taxa de Corte"].notna() & iv.tenor.notna()
            & (iv.Data >= "2005-01-01")].copy()
    ln["tbill"] = [tbill_at(curve, d, t) for d, t in zip(ln.Data, ln.tenor)]
    ln["vs_tbill"] = ln["Taxa de Corte"] - ln.tbill
    near = []
    for _, r in ln.iterrows():
        c = sw[(abs((sw.Data - r.Data).dt.days) <= 7) & (abs(sw.tenor - r.tenor) <= 45)]
        near.append(r["Taxa de Corte"] - c["Taxa de Corte"].median() if len(c) else np.nan)
    ln["vs_cupom"] = near
    ln["dec"] = ln.Data.dt.month == 12
    ln.to_csv(PROC / "line_auctions_rebenchmarked.csv", index=False)
    out.append("\n31) Line auctions re-benchmarked (cut-off rate)")
    for lab, col in [("minus same-tenor T-bill", "vs_tbill"), ("minus nearby swap cupom", "vs_cupom")]:
        a, b = ln[ln.dec][col].dropna(), ln[~ln.dec][col].dropna()
        u = stats.mannwhitneyu(a, b) if len(a) and len(b) else None
        out.append(f"  {lab}: December median {a.median():+.2f}pp (n {len(a)}) vs other months {b.median():+.2f}pp "
                   f"(n {len(b)}); Mann-Whitney p {u.pvalue:.3f}")
    out.append(f"  Share of tranches priced below the nearby swap cupom: "
               f"{(ln.vs_cupom.dropna() < 0).mean():.0%} (n {ln.vs_cupom.notna().sum()})")


def test32():
    b = bcb_csv("bcb_sgs_21195_bank_fx_position.csv") / 1000
    s = ptax()
    rows = []
    for y in range(2008, 2026):
        g = lambda yy, mm: b.get(pd.Timestamp(yy, mm, 1), np.nan)
        rows.append({"year": y, "oct": g(y, 10), "nov": g(y, 11), "dec": g(y, 12), "jan": g(y + 1, 1),
                     "feb": g(y + 1, 2), "window_pct": window_change(s, y)})
    B = pd.DataFrame(rows)
    B["nov_to_dec"] = B.dec - B.nov; B["dec_to_jan"] = B.jan - B.dec; B["dec_to_feb"] = B.feb - B.dec
    B.round(2).to_csv(TABLES / "bank_fx_position_yearend.csv", index=False)
    out.append("\n32) Banks' spot FX position (US$bn, month-end; negative = short spot dollars), 2008-2025")
    out.append(f"  Nov->Dec change: median {B.nov_to_dec.median():+.1f}bn, more short in {(B.nov_to_dec < 0).sum()} of {len(B)} years")
    out.append(f"  Dec->Jan change: median {B.dec_to_jan.median():+.1f}bn, less short in {(B.dec_to_jan > 0).sum()} of {B.dec_to_jan.notna().sum()} years")
    allm = b.diff().groupby(b.index.month).median()
    out.append("  Median monthly change, all months: " + ", ".join(f"{pd.Timestamp(2001, m, 1):%b} {v:+.1f}" for m, v in allm.items()))
    for col in ["oct", "nov", "nov_to_dec", "dec_to_jan"]:
        d = B[[col, "window_pct"]].dropna()
        rho, p = stats.spearmanr(d[col], d.window_pct)
        out.append(f"  {col} vs window return: rho {rho:+.2f} (p {p:.2f}, n {len(d)})")
    out.append(f"  Latest: Oct 2026 {b.iloc[-1]:.1f}bn (Oct 2025 {b.get(pd.Timestamp(2025, 10, 1)):.1f}bn; "
               f"Dec 2025 {b.get(pd.Timestamp(2025, 12, 1)):.1f}bn, the most short of any month on record: "
               f"{'yes' if b.min() == b.get(pd.Timestamp(2025, 12, 1)) else 'no, min ' + f'{b.min():.1f} in ' + b.idxmin().strftime('%b %Y')})")


def test32b(iv):
    """Accounting check: net client FX flow = change in banks' spot position + central bank spot operations."""
    fl = bcb_csv("bcb_sgs_11042_flow_total_monthly.csv") / 1000
    bk = bcb_csv("bcb_sgs_21195_bank_fx_position.csv") / 1000
    sp = iv[iv.Instrumento.isin(["Venda a Vista", "Compra a Vista"])].copy()
    sp["usd"] = np.where(sp.Instrumento == "Venda a Vista", -1, 1) * sp["Volume USD Aceito"].fillna(0) / 1e9
    sp["m"] = sp.liq.fillna(sp.Data).dt.to_period("M").dt.to_timestamp()
    d = pd.DataFrame({"flow": fl, "dbank": bk.diff(), "bcb_spot": sp.groupby("m").usd.sum()})
    d = d.fillna({"bcb_spot": 0}).dropna()
    d = d[d.index >= "2008-01-01"]
    d["resid"] = d.flow - d.dbank - d.bcb_spot
    d.round(2).to_csv(TABLES / "flow_identity_monthly.csv")
    dec, jan = d[d.index.month == 12], d[d.index.month == 1]
    out.append("  Accounting check, monthly 2008-2026: client flow vs (change in banks' position + BCB spot): "
               f"corr {np.corrcoef(d.flow, d.dbank + d.bcb_spot)[0, 1]:.3f}, median gap {d.resid.abs().median():.2f}bn")
    out.append(f"  Decembers 2008-2025: client outflow {dec.flow.sum():.1f}bn = banks {dec.dbank.sum():.1f}bn + BCB spot "
               f"{dec.bcb_spot.sum():.1f}bn (+ gap {dec.resid.sum():.1f}); median share taken by banks "
               f"{(dec.dbank / dec.flow)[dec.flow < 0].median():.0%}")
    out.append(f"  Januaries: median client flow {jan.flow.median():+.2f}bn, banks {jan.dbank.median():+.2f}bn, BCB spot {jan.bcb_spot.median():+.2f}bn")


def test33():
    s = ptax()
    f = bcb_csv("bcb_sgs_13961_flow_total_daily.csv", daily=True) / 1000
    r = (s.shift(1) / s - 1) * 100                      # real's daily % change (positive = stronger)
    df = pd.DataFrame({"r": r, "f": f}).dropna()
    seas = df[((df.index.month == 11) & (df.index.day >= 16)) | (df.index.month.isin([12, 1]))
              | ((df.index.month == 2) & (df.index.day <= 15))]
    seas = seas[seas.index >= "2008-01-01"]
    out.append("\n33) Daily real return vs daily net FX flow (US$bn), 16 Nov - 15 Feb, 2008-2025")
    full = df[df.index >= "2008-01-01"]
    res = []
    for k in range(-5, 6):                               # k>0: flow k days AFTER the return
        x = full.f.shift(-k)
        m = seas.index
        d = pd.DataFrame({"r": full.r, "x": x}).loc[m].dropna()
        rho, p = stats.spearmanr(d.r, d.x)
        res.append({"lag": k, "rho": rho, "p": p, "n": len(d)})
    R = pd.DataFrame(res)
    R.round(3).to_csv(TABLES / "price_flow_leadlag.csv", index=False)
    out.append("  Spearman rho of return on day t with flow on day t+k (k>0 = flow comes later):")
    out.append("  " + ", ".join(f"k={int(a.lag):+d}: {a.rho:+.3f}{'*' if a.p < 0.05 else ''}" for _, a in R.iterrows()))
    # Cumulative: return over 1-15 Dec vs flow over 16-31 Dec, per year
    rows = []
    for y in range(2008, 2026):
        ret1 = window_change(s, y, (12, 1), (12, 15)) if False else (s.asof(pd.Timestamp(y, 11, 30)) / s.asof(pd.Timestamp(y, 12, 15)) - 1) * 100
        f2 = f[(f.index >= f"{y}-12-16") & (f.index <= f"{y}-12-31")].sum()
        f1 = f[(f.index >= f"{y}-12-01") & (f.index <= f"{y}-12-15")].sum()
        ret2 = (s.asof(pd.Timestamp(y, 12, 15)) / s.asof(pd.Timestamp(y, 12, 31)) - 1) * 100
        rows.append({"year": y, "real_1_15dec": ret1, "flow_1_15dec": f1, "flow_16_31dec": f2, "real_16_31dec": ret2})
    C = pd.DataFrame(rows)
    C.round(3).to_csv(TABLES / "december_halves.csv", index=False)
    for a, b in [("real_1_15dec", "flow_16_31dec"), ("real_1_15dec", "flow_1_15dec"), ("real_16_31dec", "flow_16_31dec")]:
        rho, p = stats.spearmanr(C[a], C[b])
        out.append(f"  {a} vs {b}: rho {rho:+.2f} (p {p:.2f}, n {len(C)})")
    out.append(f"  Medians: real 1-15 Dec {C.real_1_15dec.median():+.2f}%, 16-31 Dec {C.real_16_31dec.median():+.2f}%; "
               f"flow 1-15 Dec {C.flow_1_15dec.median():+.2f}bn, 16-31 Dec {C.flow_16_31dec.median():+.2f}bn")


def test34():
    oi = pd.read_csv(PROC / "b3_dollar_options_oi_20261202.csv")
    piv = oi.pivot_table(index="expiry", columns="type", values="usd_m", aggfunc="sum")
    out.append("\n34) Options aligned to the trade's dates (B3, 2 Dec 2026)")
    for e, r in piv.iterrows():
        out.append(f"  {e}: dollar calls US${r['dollar call']:,.0f}m, puts US${r['dollar put']:,.0f}m "
                   f"(calls/puts {r['dollar call'] / r['dollar put']:.2f})")
    s, ny = ptax(), fred("DEXBZUS")
    rows = []
    for y in range(FIRST_YEAR, LAST_YEAR + 1):
        rv = {}
        for lab, ser in [("ptax", s), ("ny_noon", ny)]:
            w = ser[(ser.index > pd.Timestamp(y, 12, 18)) & (ser.index <= pd.Timestamp(y + 1, 1, 27))]
            w0 = ser[ser.index <= pd.Timestamp(y, 12, 18)].iloc[-1:]
            x = np.log(pd.concat([w0, w]).astype(float)).diff().dropna()
            rv[lab] = x.std() * np.sqrt(252) * 100 if len(x) > 10 else np.nan
        rows.append({"year": y, **rv})
    V = pd.DataFrame(rows).set_index("year")
    V.round(2).to_csv(TABLES / "realized_vol_window_two_sources.csv")
    out.append(f"  Realised vol over 18 Dec-27 Jan, 2003-2025: PTAX median {V.ptax.median():.1f}%, "
               f"NY noon median {V.ny_noon.median():.1f}% (NY/PTAX ratio median {(V.ny_noon / V.ptax).median():.2f})")
    out.append(f"  Feb-27 ATM implied 15.44% (expiry 1 Feb 2027, covers the window) exceeded NY-noon realised in "
               f"{(V.ny_noon < 15.44).sum()} of {V.ny_noon.notna().sum()} years")


def main():
    out.clear()
    iv = load_interventions(); curve = tbill_curve()
    sw = test30(iv, curve); test31(iv, curve, sw); test32(); test32b(iv); test33(); test34()
    txt = "\n".join(out)
    (TABLES / "summary_onshore_dollar.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
