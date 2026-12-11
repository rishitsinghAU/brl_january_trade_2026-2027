"""Why might the window work? Test the FX-flow explanation with BCB data.

Series (BCB SGS, US$ million, negative = money leaving Brazil):
  11042 total FX flow (monthly)        13961 total FX flow (daily)
  21195 banks' FX position             29561-29564 financial channel: services, income
                                       (dividends, interest, remittances), domestic capital, foreign capital
Outputs: flows_by_month.csv, flow_signal_tests.csv, summary_flows.txt
"""
import pandas as pd
from scipy import stats
from common import bcb_csv, ptax, window_change, TABLES, FIRST_YEAR, LAST_YEAR

COMPONENTS = {
    "Dividends, interest & other income sent abroad": "bcb_sgs_29562_fin_income.csv",
    "Foreign investment": "bcb_sgs_29564_fin_foreign_capital.csv",
    "Services": "bcb_sgs_29561_fin_services.csv",
    "Brazilian residents' capital": "bcb_sgs_29563_fin_domestic_capital.csv",
}


def month_total(s, y, m):
    v = s[(s.index.year == y) & (s.index.month == m)]
    return v.sum() if len(v) else float("nan")


def main():
    out = []
    comp = pd.DataFrame({k: bcb_csv(v) for k, v in COMPONENTS.items()})
    c = comp[(comp.index >= "2011-01-01") & (comp.index < "2026-01-01")]
    by_m = (c.groupby(c.index.month).mean() / 1000)
    by_m.index = [pd.Timestamp(2001, m, 1).strftime("%b") for m in by_m.index]
    by_m.round(3).to_csv(TABLES / "flows_by_month.csv")
    out.append("Average monthly flow, US$bn, 2011-2025:")
    out.append(by_m.loc[["Oct", "Nov", "Dec", "Jan", "Feb"]].round(2).to_string())

    # Does the size of December's outflow predict the window?
    s = ptax()
    total_m = bcb_csv("bcb_sgs_11042_flow_total_monthly.csv")
    daily = bcb_csv("bcb_sgs_13961_flow_total_daily.csv", daily=True)
    banks = bcb_csv("bcb_sgs_21195_bank_fx_position.csv")
    years = range(FIRST_YEAR, LAST_YEAR + 1)
    X = pd.DataFrame({
        "window_pct": [window_change(s, y) for y in years],
        "dec_total_flow_bn": [month_total(total_m, y, 12) / 1000 for y in years],
        "dec_1_to_12_flow_bn": [daily[(daily.index >= f"{y}-12-01") & (daily.index <= f"{y}-12-12")].sum() / 1000
                                if y >= 2008 else float("nan") for y in years],
        "dec_income_bn": [month_total(comp.iloc[:, 0], y, 12) / 1000 for y in years],
        "dec_foreign_inv_bn": [month_total(comp.iloc[:, 1], y, 12) / 1000 for y in years],
        "nov_bank_position_bn": [month_total(banks, y, 11) / 1000 for y in years],
        "jan_foreign_inv_bn": [month_total(comp.iloc[:, 1], y + 1, 1) / 1000 for y in years],
    }, index=years)
    X.round(3).to_csv(TABLES / "flow_signals_by_year.csv")
    tests = []
    for col in X.columns[1:]:
        d = X[["window_pct", col]].dropna()
        r, p = stats.pearsonr(d[col], d["window_pct"])
        rho, _ = stats.spearmanr(d[col], d["window_pct"])
        tests.append({"signal": col, "n": len(d), "corr": r, "p_value": p, "rank_corr": rho})
    T = pd.DataFrame(tests)
    T.round(3).to_csv(TABLES / "flow_signal_tests.csv", index=False)
    out.append("\nCorrelation with the window result (flows: negative = outflow):")
    out.append(T.round(2).to_string(index=False))

    # Daily profile of cumulative flow from 1 Dec
    prof = []
    for y in range(2008, LAST_YEAR + 1):
        w = daily[(daily.index >= f"{y}-12-01") & (daily.index <= f"{y + 1}-01-31")]
        prof.append(pd.Series(w.values.cumsum() / 1000).iloc[:40].reset_index(drop=True))
    Pr = pd.concat(prof, axis=1).mean(axis=1)
    Pr.round(3).to_csv(TABLES / "cumulative_flow_from_1dec.csv", header=["avg_cum_flow_bn"])
    out.append(f"\nAverage cumulative flow from 1 Dec bottoms at {Pr.min():+.1f}bn on business day {Pr.idxmin()} (about New Year)")

    out.append(f"\n2026 context: Oct foreign investment {comp.iloc[:, 1].loc['2026-10'].iloc[0] / 1000:+.1f}bn "
               f"(avg Oct {by_m.loc['Oct'].iloc[1]:+.1f}); Nov total to 27th {daily[daily.index >= '2026-11-01'].sum() / 1000:+.1f}bn; "
               f"banks' FX position Oct {banks.loc['2026-10'].iloc[0] / 1000:+.1f}bn")
    text = "\n".join(out)
    (TABLES / "summary_flows.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
