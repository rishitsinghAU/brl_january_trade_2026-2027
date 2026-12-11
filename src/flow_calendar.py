"""Test 29 (9 Dec 2026): flow calendar for the trade window, 18 Dec 2026 to 27 Jan 2027.

Normal year: BCB daily FX flow (SGS 13961), summed by calendar week of each season, 2008-09 to 2025-26.
This year: dated events and adjustments versus a normal window, each with a bad / central / good estimate for the real.
The adjustments are judgement, built from tests 22-28; their basis is written next to each one.
Sign: + = dollars into Brazil (supports the real), - = dollars out. US$ billion.
Outputs: outputs/tables/flow_calendar.csv, outputs/tables/flow_calendar_items.csv, outputs/tables/summary_flow_calendar.txt
"""
import pandas as pd
from common import TABLES, bcb_csv

WEEKS = [("21-24 Dec", (12, 19), (12, 24), 0), ("25-31 Dec", (12, 25), (12, 31), 0), ("1-8 Jan", (1, 1), (1, 8), 1),
         ("9-15 Jan", (1, 9), (1, 15), 1), ("16-22 Jan", (1, 16), (1, 22), 1), ("23-27 Jan", (1, 23), (1, 27), 1)]
FX = 5.67  # PTAX on 7 Dec 2026

# item, week, bad (most dollar outflow), central, good (least), basis
ITEMS = [
    ("Petrobras dividend, foreign holders on B3", "21-24 Dec", -0.68, -0.34, 0.00,
     "R$15.6bn paid 23 Dec; 24.87% held by foreigners on B3 = R$3.9bn. Paid in reais, so conversion is a choice; central: half converts. "
     "Extra versus last year, when Petrobras's 3Q dividend paid in Feb-Mar"),
    ("Petrobras dividend, ADR holders", "25-31 Dec", -0.57, -0.57, -0.45,
     "20.80% held as ADRs = R$3.2bn, paid in dollars from 31 Dec, so the depositary must buy dollars"),
    ("Foreign parents keep more 2026 profit in Brazil", "21-24 Dec", 0.20, 0.40, 0.65,
     "Reinvested earnings Jan-Oct US$46.0bn vs 27.6bn avg (test 22). Assumes December parent remittances 10-30% below normal; "
     "about 45% of December's outflow falls after the 18th"),
    ("Foreign parents keep more 2026 profit in Brazil", "25-31 Dec", 0.20, 0.40, 0.65, "As above"),
    ("Unlisted dividend backlog paid out", "1-8 Jan", -1.00, -0.30, 0.00,
     "End-2025 stock US$37.1bn, mostly foreign parents of unlisted firms (tests 22, 27). Central: paid evenly to 2028 (~US$1.5bn a month). "
     "Low: a tenth of the stock in the window, weighted to January when the real is strong"),
    ("Unlisted dividend backlog paid out", "9-15 Jan", -0.70, -0.25, 0.00, "As above"),
    ("Unlisted dividend backlog paid out", "16-22 Jan", -0.70, -0.25, 0.00, "As above"),
    ("Unlisted dividend backlog paid out", "23-27 Jan", -0.60, -0.20, 0.00, "As above"),
    ("Residents send more abroad than usual", "25-31 Dec", -0.80, -0.20, 0.50,
     "2026 cash pace US$4.3bn a month vs ~1.8bn historical (test 28); October slowed to 2.6bn and BoP showed net repatriation. "
     "Central: half the 2026 excess. December is the one month residents usually repatriate"),
    ("Residents send more abroad than usual", "1-8 Jan", -1.10, -0.40, 0.40, "January is residents' heaviest outflow month"),
    ("Residents send more abroad than usual", "9-15 Jan", -0.80, -0.30, 0.30, "As above"),
    ("Residents send more abroad than usual", "16-22 Jan", -0.50, -0.20, 0.20, "As above"),
    ("Residents send more abroad than usual", "23-27 Jan", -0.30, -0.10, 0.10, "As above"),
    ("Foreign bond buyers return, versus normal", "9-15 Jan", -0.80, 0.20, 1.20,
     "January is the biggest month for foreign buying of local debt (+US$2.9bn avg, 13 of 15 years; Jan 2026 +6.9bn). "
     "Carry per unit of implied vol 0.62. Central slightly above normal; low if the fiscal amendment disappoints"),
    ("Foreign bond buyers return, versus normal", "16-22 Jan", -0.70, 0.20, 1.00, "As above"),
    ("Foreign bond buyers return, versus normal", "23-27 Jan", -0.50, 0.10, 0.80, "As above"),
    ("Dealers' option hedges roll off at the 4 Jan expiry", "1-8 Jan", -2.00, 0.80, 1.50,
     "If dealers sold the 4 Jan dollar calls, they hold about US$1.5bn of dollars at 5.67 (interpolated from options.py). "
     "Expiry below 5.85 releases them. Low: a rise toward 6.00 first forces extra buying"),
    ("Itau and Bradesco monthly interest on capital, foreign holders", "1-8 Jan", -0.05, -0.03, 0.00,
     "About R$0.2bn each, paid 4 Jan"),
]


def main():
    d = bcb_csv("bcb_sgs_13961_flow_total_daily.csv", daily=True) / 1000
    rows = []
    for y in range(2008, 2026):
        r = {"season": y}
        for lab, a, b, off in WEEKS:
            r[lab] = d[(d.index >= pd.Timestamp(y + off, *a)) & (d.index <= pd.Timestamp(y + off, *b))].sum()
        rows.append(r)
    B = pd.DataFrame(rows).set_index("season"); B["Window"] = B.sum(axis=1)
    B.round(3).to_csv(TABLES / "window_weekly_flows_by_season.csv")
    I = pd.DataFrame(ITEMS, columns=["item", "week", "bad", "central", "good", "basis"])
    I.to_csv(TABLES / "flow_calendar_items.csv", index=False)
    labs = [w[0] for w in WEEKS]
    adj = I.groupby("week")[["bad", "central", "good"]].sum().reindex(labs).fillna(0)
    cal = pd.DataFrame({"normal_median": B[labs].median(), "normal_q25": B[labs].quantile(.25), "normal_q75": B[labs].quantile(.75),
                        "adj_bad": adj.bad, "adj_central": adj.central, "adj_good": adj.good})
    cal["this_year_central"] = cal.normal_median + cal.adj_central
    cal["this_year_bad"] = cal.normal_median + cal.adj_bad
    cal["this_year_good"] = cal.normal_median + cal.adj_good
    tot = cal.sum(); tot.name = "Window"; cal = pd.concat([cal, tot.to_frame().T])
    cal.loc["Window", ["normal_median", "normal_q25", "normal_q75"]] = [B.Window.median(), B.Window.quantile(.25), B.Window.quantile(.75)]
    for k in ("central", "bad", "good"):
        cal.loc["Window", f"this_year_{k}"] = B.Window.median() + cal.loc["Window", f"adj_{k}"]
    cal.round(2).to_csv(TABLES / "flow_calendar.csv")
    by_item = I.groupby("item", sort=False)[["bad", "central", "good"]].sum()
    out = ["TEST 29  Flow calendar, 18 Dec 2026 - 27 Jan 2027 (US$bn; + = into Brazil)",
           cal[["normal_median", "normal_q25", "normal_q75", "adj_central", "this_year_central", "this_year_bad", "this_year_good"]].round(2).to_string(),
           "\nAdjustments by item over the window (bad / central / good for the real):"]
    out += [f"  {k:62s} {v.bad:+.2f} / {v.central:+.2f} / {v.good:+.2f}" for k, v in by_item.iterrows()]
    out.append(f"\nNormal window by season: 2023-24 {B.loc[2023, 'Window']:+.1f}, 2024-25 {B.loc[2024, 'Window']:+.1f}, 2025-26 {B.loc[2025, 'Window']:+.1f}")
    out.append(f"December weeks share of the normal window outflow: {B[labs[:2]].sum(axis=1).median():+.2f} of {B.Window.median():+.2f} (medians)")
    text = "\n".join(out); (TABLES / "summary_flow_calendar.txt").write_text(text); print(text)


if __name__ == "__main__":
    main()
