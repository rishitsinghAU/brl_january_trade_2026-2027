"""The core study: how has the real done from 18 Dec to 27 Jan, and is that window special?

Outputs (outputs/tables):
  window_by_year.csv     year-by-year real % change in the window, plus Dec and Jan legs
  season_paths.csv       daily path of the real from 1 Dec to 1 Feb, every season (for chart 1)
  placebo_windows.csv    the same 26-business-day window started on 24 dates through the year
  peers_window.csv       real, peso, rand, EM dollar index in the same window (2006-2025)
  instruments.csv        forward vs forward+stop vs put spread, historical outcomes
  summary.txt            headline numbers
"""
import numpy as np
import pandas as pd
from scipy import stats
from common import (ptax, fred, window_change, real_change, value_on_or_before, TABLES,
                    FIRST_YEAR, LAST_YEAR, CARRY_PCT, STOP_PCT, ENTRY, EXIT)

LOSING_YEAR_CAUSE = {  # entry year -> classification; EM-wide = Fed EM dollar index fell 1% or more in the window (mechanism.py)
    2009: "Brazil-specific (EM flat)", 2013: "EM-wide sell-off (Fed tapering)", 2015: "EM-wide sell-off; Levy exits",
    2019: "Brazil-specific (EM flat)", 2020: "Brazil-specific (EM flat)",
}


def main():
    s = ptax()
    years = range(FIRST_YEAR, LAST_YEAR + 1)
    out = []

    # ---------- 1. Year by year ----------
    rows = []
    for y in years:
        rows.append({
            "entry_year": y,
            "window_pct": window_change(s, y),
            "dec_leg_pct": real_change(s, pd.Timestamp(y, *ENTRY), pd.Timestamp(y + 1, 1, 5)),
            "jan_leg_pct": real_change(s, pd.Timestamp(y + 1, 1, 5), pd.Timestamp(y + 1, *EXIT)),
            "cause_if_lost": LOSING_YEAR_CAUSE.get(y, ""),
        })
    W = pd.DataFrame(rows).set_index("entry_year")
    W.round(3).to_csv(TABLES / "window_by_year.csv")
    x = W["window_pct"]
    t = stats.ttest_1samp(x, 0)
    out += [f"Window 18 Dec -> 27 Jan, entry years {FIRST_YEAR}-{LAST_YEAR} (n={len(x)})",
            f"  real stronger in {(x > 0).sum()} of {len(x)} years ({(x > 0).mean():.0%}); mean {x.mean():+.2f}%, median {x.median():+.2f}%",
            f"  t = {t.statistic:.2f}, p = {t.pvalue:.3f}",
            f"  since 2012: stronger in {(x.loc[2012:] > 0).mean():.0%} of years, mean {x.loc[2012:].mean():+.2f}%",
            f"  December leg (18 Dec-5 Jan) mean {W.dec_leg_pct.mean():+.2f}% (wins {(W.dec_leg_pct > 0).mean():.0%}); "
            f"January leg (5-27 Jan) mean {W.jan_leg_pct.mean():+.2f}% (wins {(W.jan_leg_pct > 0).mean():.0%})"]

    # ---------- 2. Season paths for chart 1 ----------
    paths = {}
    for y in years:
        w = s[(s.index >= pd.Timestamp(y, 12, 1)) & (s.index <= pd.Timestamp(y + 1, 2, 1))]
        idx = pd.date_range(pd.Timestamp(y, 12, 1), pd.Timestamp(y + 1, 2, 1), freq="D")
        w = w.reindex(idx).ffill().bfill()
        paths[y] = (w.iloc[0] / w - 1).values * 100        # positive = real stronger since 1 Dec
    P = pd.DataFrame(paths, index=pd.date_range("2000-12-01", "2001-02-01", freq="D").strftime("%d %b"))
    P.round(3).to_csv(TABLES / "season_paths.csv")

    # ---------- 3. Placebo windows ----------
    lp = np.log(s)
    plac = []
    for m in range(1, 13):
        for d in (3, 18):
            vals = []
            for y in years:
                a = lp[lp.index <= pd.Timestamp(y, m, d)]
                if len(a) == 0:
                    continue
                i = lp.index.get_loc(a.index[-1])
                if i + 26 < len(lp):
                    vals.append((np.exp(lp.iloc[i] - lp.iloc[i + 26]) - 1) * 100)
            v = np.array(vals)
            plac.append({"start": f"{d:02d} {pd.Timestamp(2001, m, 1):%b}", "month": m, "day": d,
                         "mean_pct": v.mean(), "win_rate": (v > 0).mean(), "n": len(v)})
    PL = pd.DataFrame(plac)
    PL["rank"] = PL["mean_pct"].rank(ascending=False).astype(int)
    PL.round(3).to_csv(TABLES / "placebo_windows.csv", index=False)
    ours = PL[(PL.month == 12) & (PL.day == 18)].iloc[0]
    out.append(f"Placebo: 18 Dec ranks {ours['rank']} of {len(PL)} start dates (mean {ours.mean_pct:+.2f}%, wins {ours.win_rate:.0%}); "
               f"next best {PL.sort_values('mean_pct', ascending=False).iloc[1].start} ({PL.mean_pct.nlargest(2).iloc[1]:+.2f}%)")

    # ---------- 4. Peers ----------
    peers = {"Brazilian real": s, "Mexican peso": fred("DEXMXUS"), "South African rand": fred("DEXSFUS"),
             "EM currencies (Fed index)": fred("DTWEXEMEGS")}
    PE = pd.DataFrame({k: [window_change(v, y) for y in range(2006, LAST_YEAR + 1)] for k, v in peers.items()},
                      index=range(2006, LAST_YEAR + 1))
    PE.round(3).to_csv(TABLES / "peers_window.csv")
    out.append("Peers 2006-2025 (mean % change vs USD, positive = stronger; share of years stronger):")
    for k in PE:
        out.append(f"  {k:28s} {PE[k].mean():+.2f}%   {(PE[k] > 0).mean():.0%}")

    # ---------- 5. Instruments ----------
    inst = []
    for y in years:
        e = pd.Timestamp(y, *ENTRY)
        path = s[(s.index >= s[s.index <= e].index[-1]) & (s.index <= pd.Timestamp(y + 1, *EXIT))]
        real = (path.iloc[0] / path - 1) * 100                 # real % change from entry
        fwd = real.iloc[-1] + CARRY_PCT
        hit = real <= -STOP_PCT * 100 / (100 + STOP_PCT)       # USD/BRL up STOP_PCT% == real down ~3.85%
        fwd_stop = (-STOP_PCT * 100 / (100 + STOP_PCT) + CARRY_PCT / 2) if hit.any() else fwd
        usd_move = path.iloc[-1] / path.iloc[0] - 1            # USD/BRL change, for the put spread
        put_spread = max(0.0, min(-0.025 - usd_move, 0.045)) * 100   # strikes 2.5% / 7% below entry
        inst.append({"entry_year": y, "forward_pct": fwd, "forward_stop_pct": fwd_stop, "put_spread_payoff_pct": put_spread})
    I = pd.DataFrame(inst).set_index("entry_year")
    I.round(3).to_csv(TABLES / "instruments.csv")
    cost = 0.81   # put spread premium, % of spot, priced off the B3 surface of 1 Dec 2026 (see option_pricing.py)
    out.append("Instruments (historical outcome, % of notional):")
    for c in ["forward_pct", "forward_stop_pct"]:
        out.append(f"  {c:18s} mean {I[c].mean():+.2f}%  wins {(I[c] > 0).mean():.0%}  worst {I[c].min():+.2f}%")
    out.append(f"  put spread         mean payoff {I.put_spread_payoff_pct.mean():.2f}% vs cost {cost}% "
               f"= {I.put_spread_payoff_pct.mean() / cost:.2f}x; beats cost in {(I.put_spread_payoff_pct > cost).mean():.0%} of years")

    text = "\n".join(out)
    (TABLES / "summary_window.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
