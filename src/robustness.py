"""Tests 16-21 (8 Dec 2026): conditioning variables, an out-of-sample check, and the revised trade rules.

Outputs (outputs/tables/):
  summary_robustness.txt      every number quoted in the article from tests 16-21
  conditioning_by_year.csv    pre-window move, entry vol, election and Fed flags, per year
  walk_forward.csv            test 20: window picked from the prior 10 years, and its result
  rules_backtest.csv          test 21: old rule vs vol-scaled stop vs split entry, per year

Sign convention: positive = the real got stronger against the dollar.
"""
import numpy as np
import pandas as pd
from scipy import stats
from common import (ptax, fred, real_change, window_change, value_on_or_before, TABLES,
                    FIRST_YEAR, LAST_YEAR, CARRY_PCT, STOP_PCT, ENTRY, EXIT)

YEARS = list(range(FIRST_YEAR, LAST_YEAR + 1))
ELECTION_YEARS = [2006, 2010, 2014, 2018, 2022]            # Brazilian presidential elections in the sample
FOMC_DEC_HIKES = [2004, 2005, 2015, 2016, 2017, 2018, 2022]  # December FOMC meetings that raised the target rate

# Revised trade rules (stated 8 Dec 2026, before this backtest was run)
STOP_K = 1.2           # stop distance = 1.2 x expected standard deviation of the window
RISK_PCT = 1.0         # loss at the stop, % of book
OLD_NOTIONAL = 25.0    # % of book under the old rule (4% stop ~ 1% of book)
IMPLIED_VOL_2026 = 15.44   # B3 Feb-27 ATM implied vol, 1 Dec 2026: first expiry after the exit (see options.py)


def realized_vol(lr, end, days=63):
    return lr[:end].iloc[-days:].std() * np.sqrt(252) * 100


def path_from(s, start, end):
    """USD/BRL closes from the last fixing on or before `start` to `end`."""
    first = s[s.index <= start].index[-1]
    return s[(s.index >= first) & (s.index <= end)]


def leg_return(path, stop_pct, carry_pct):
    """Real's % return for a long-real leg held over `path` with a stop at USD/BRL +stop_pct% from entry.
    Carry accrues pro rata to the exit day. Returns (return %, stopped?)."""
    real = (path.iloc[0] / path - 1) * 100
    limit = -stop_pct * 100 / (100 + stop_pct)          # USD/BRL +x%  ==  real -x/(1+x)
    hit = np.where(real.values <= limit)[0]
    n = len(path) - 1
    if len(hit):
        i = hit[0]
        return limit + carry_pct * i / n, True
    return real.iloc[-1] + carry_pct, False


def main():
    s = ptax()
    lr = np.log(s).diff()
    mx, em = fred("DEXMXUS"), fred("DTWEXEMEGS")
    win = pd.Series({y: window_change(s, y) for y in YEARS})
    out = []

    # ---------- 16. Pre-window move ----------
    out.append("TEST 16  Real's move before entry vs the window (Spearman; split at the median)")
    cond = pd.DataFrame(index=YEARS)
    cond["window_pct"] = win
    for lab, (m, d) in {"31 Aug": (8, 31), "30 Sep": (9, 30), "31 Oct": (10, 31), "30 Nov": (11, 30)}.items():
        pre = pd.Series({y: real_change(s, pd.Timestamp(y, m, d), pd.Timestamp(y, 12, 18)) for y in YEARS})
        cond[f"pre_{m:02d}{d}"] = pre
        rho, pv = stats.spearmanr(pre, win)
        lo, hi = win[pre < pre.median()], win[pre >= pre.median()]
        now = real_change(s, pd.Timestamp(2026, m, d), s.index[-1])
        out.append(f"  from {lab}: rho {rho:+.2f} (p {pv:.3f}) | bigger falls {lo.mean():+.2f}% ({(lo > 0).mean():.0%} up, n={len(lo)})"
                   f" | rest {hi.mean():+.2f}% ({(hi > 0).mean():.0%} up, n={len(hi)}) | 2026 to {s.index[-1].date()}: {now:+.2f}%")
    pre = cond["pre_0930"]
    for drop in ([2008], [2008, 2020], [2008, 2015, 2020]):
        k = [y for y in YEARS if y not in drop]
        rho, pv = stats.spearmanr(pre[k], win[k]); out.append(f"  30 Sep, dropping {drop}: rho {rho:+.2f} (p {pv:.3f})")
    pre_em = pd.Series({y: real_change(em, pd.Timestamp(y, 9, 30), pd.Timestamp(y, 12, 18)) for y in YEARS if y >= 2006})
    idio = (pre - pre_em).dropna()
    rho, pv = stats.spearmanr(idio, win[idio.index])
    now_b = real_change(s, pd.Timestamp(2026, 9, 30), s.index[-1])
    now_e = real_change(em, pd.Timestamp(2026, 9, 30), em.index[-1])
    out.append(f"  Brazil-specific part (real minus EM index, 30 Sep-18 Dec, 2006-2025): rho {rho:+.2f} (p {pv:.3f})")
    out.append(f"  2026: real {now_b:+.2f}% to {s.index[-1].date()}, EM index {now_e:+.2f}% to {em.index[-1].date()}, Brazil-specific {now_b - now_e:+.2f}%")
    out.append(f"  2026 rank: {int((pre < now_b).sum()) + 1} of {len(pre) + 1} (1 = largest fall)")
    cheap = pd.Series({y: (s[:pd.Timestamp(y, 12, 18)].iloc[-1] / s[:pd.Timestamp(y, 12, 18)].iloc[-250:].mean() - 1) * 100 for y in YEARS})
    cond["usdbrl_vs_1y_avg"] = cheap
    rho, pv = stats.spearmanr(cheap, win); out.append(f"  Level check, USD/BRL vs its 1-year average: rho {rho:+.2f} (p {pv:.2f})")

    # ---------- 17. Election years ----------
    cond["election"] = cond.index.isin(ELECTION_YEARS)
    e, ne = win[ELECTION_YEARS], win.drop(ELECTION_YEARS)
    out.append("\nTEST 17  Presidential-election years")
    out.append("  " + ", ".join(f"{y}: {v:+.2f}%" for y, v in e.items()) + f" | mean {e.mean():+.2f}%, {int((e > 0).sum())} of {len(e)} up")
    out.append(f"  other years: mean {ne.mean():+.2f}%, {(ne > 0).mean():.0%} up | 2014 pre-move {pre[2014]:+.2f}%")

    # ---------- 18. December Fed hikes ----------
    cond["fomc_dec_hike"] = cond.index.isin(FOMC_DEC_HIKES)
    f, nf = win[FOMC_DEC_HIKES], win.drop(FOMC_DEC_HIKES)
    out.append("\nTEST 18  December FOMC hikes")
    out.append("  " + ", ".join(f"{y}: {v:+.2f}%" for y, v in f.items()) + f" | mean {f.mean():+.2f}%, {int((f > 0).sum())} of {len(f)} up")
    out.append(f"  other years: mean {nf.mean():+.2f}%, {(nf > 0).mean():.0%} up")

    # ---------- 19. Long real / short peso ----------
    yy = [y for y in YEARS if y >= 2006]
    b = win[yy]; m_ = pd.Series({y: window_change(mx, y) for y in yy}); rel = b - m_
    out.append("\nTEST 19  Long real / short peso vs long real (2006-2025)")
    for lab, x in (("long real", b), ("real minus peso", rel)):
        out.append(f"  {lab:16s} mean {x.mean():+.2f}%  sd {x.std():.2f}  mean/sd {x.mean() / x.std():.2f}  up {(x > 0).mean():.0%}  worst {x.min():+.2f}%")
    out.append(f"  correlation real vs peso in the window: {b.corr(m_):.2f}")

    # ---------- 20. Walk-forward seasonal selection ----------
    out.append("\nTEST 20  Walk-forward: pick the best 40-day window from the prior 10 years only, trade it next year")
    days = [d for d in pd.date_range("2001-01-01", "2001-12-31", freq="D")]
    def fwd40(y, d):
        st = pd.Timestamp(y, d.month, d.day); return real_change(s, st, st + pd.Timedelta(days=40))
    R = {(y, d.strftime("%m-%d")): fwd40(y, d) for y in YEARS for d in days}
    rows = []
    for Y in range(2013, LAST_YEAR + 1):
        med = {}
        for d in days:
            k = d.strftime("%m-%d"); v = [R[(y, k)] for y in range(Y - 10, Y) if not np.isnan(R[(y, k)])]
            if len(v) >= 8: med[k] = np.median(v)
        order = sorted(med, key=med.get, reverse=True)
        best = order[0]
        rows.append({"year": Y, "picked_start": best, "picked_median_pct": med[best], "rank_of_18dec": order.index("12-18") + 1,
                     "n_starts": len(order), "picked_result_pct": R[(Y, best)], "our_window_pct": win.get(Y)})
    WF = pd.DataFrame(rows).set_index("year"); WF.round(3).to_csv(TABLES / "walk_forward.csv")
    early, late = WF.loc[:2019], WF.loc[2020:]
    out.append(f"  all 2013-2025: picked-window mean {WF.picked_result_pct.mean():+.2f}%, {(WF.picked_result_pct > 0).mean():.0%} up")
    out.append(f"  2013-2019: picks {sorted(set(early.picked_start))}; {int((early.picked_result_pct > 0).sum())} of {len(early)} up; "
               f"18 Dec ranked {early.rank_of_18dec.min()}-{early.rank_of_18dec.max()} of 365")
    out.append(f"  2020-2025: picks {sorted(set(late.picked_start))}; {int((late.picked_result_pct > 0).sum())} of {len(late)} up, "
               f"mean {late.picked_result_pct.mean():+.2f}%; 18 Dec ranked {late.rank_of_18dec.min()}-{late.rank_of_18dec.max()}")
    out.append(f"  worst rank of 18 Dec in any lookback: {WF.rank_of_18dec.max()} of 365 (top {WF.rank_of_18dec.max() / 365:.0%})")
    out.append(f"  our window itself, 2020-2025: {int((win.loc[2020:] > 0).sum())} of {len(win.loc[2020:])} up, mean {win.loc[2020:].mean():+.2f}%")

    # ---------- 21. Entry volatility, vol-scaled stop, split entry ----------
    out.append("\nTEST 21  Entry volatility and the revised rules")
    vol = pd.Series({y: realized_vol(lr, pd.Timestamp(y, *ENTRY)) for y in YEARS})
    cond["realized_vol_63d"] = vol
    rho, pv = stats.spearmanr(vol, win); top = vol >= vol.quantile(0.8)
    out.append(f"  63-day realised vol at entry vs window: rho {rho:+.2f} (p {pv:.2f})")
    out.append("  top-fifth vol years: " + ", ".join(f"{y} ({vol[y]:.1f}% vol): {win[y]:+.2f}%" for y in vol[top].index)
               + f" | mean {win[top].mean():+.2f}%, {int((win[top] > 0).sum())} of {int(top.sum())} up")
    out.append(f"  other years: mean {win[~top].mean():+.2f}%, {(win[~top] > 0).mean():.0%} up")
    out.append(f"  2026 63-day realised vol to {s.index[-1].date()}: {realized_vol(lr, s.index[-1]):.1f}% (top-fifth cut-off {vol.quantile(0.8):.1f}%)")
    peak = pd.Series({y: s[(s.index >= pd.Timestamp(y, 12, 1)) & (s.index <= pd.Timestamp(y, 12, 31))].idxmax().day for y in YEARS})
    cond["dec_peak_day"] = peak
    rho, pv = stats.spearmanr(peak.index, peak.values)
    out.append(f"  December USD/BRL peak after the 18th: {(peak > 18).mean():.0%} of years; since 2018 {(peak.loc[2018:] > 18).mean():.0%} "
               f"({[y for y in peak.loc[2018:].index if peak[y] > 18]}); trend rho {rho:+.2f} (p {pv:.2f})")

    rows = []
    for y in YEARS:
        start, end = pd.Timestamp(y, *ENTRY), pd.Timestamp(y + 1, *EXIT)
        full = path_from(s, start, end)
        dec = s[(s.index >= pd.Timestamp(y, 12, 1)) & (s.index <= pd.Timestamp(y, 12, 31))]
        b_path = full[full.index >= dec.index[-1]]
        n_full = len(full) - 1
        carry_b = CARRY_PCT * (len(b_path) - 1) / n_full
        sd_win = vol[y] * np.sqrt(n_full / 252)              # expected sd of the window, from realised vol (no implied history)
        vstop = STOP_K * sd_win
        r = {"year": y, "vol": vol[y], "window_sd_pct": sd_win, "vol_stop_pct": vstop}
        # A: old rule. single entry, 4% stop, 25% notional
        a, ah = leg_return(full, STOP_PCT, CARRY_PCT)
        r.update(old_ret=a, old_stopped=ah, old_book=a * OLD_NOTIONAL / 100)
        # B: single entry, vol-scaled stop, notional sized so the stop costs RISK_PCT
        bb, bh = leg_return(full, vstop, CARRY_PCT); notional = RISK_PCT / (vstop * 100 / (100 + vstop)) * 100
        r.update(vol_ret=bb, vol_stopped=bh, vol_notional=notional, vol_book=bb * notional / 100)
        # C: split entry, 4% stop on each half, 25% notional in total
        c1, c1h = leg_return(full, STOP_PCT, CARRY_PCT); c2, c2h = leg_return(b_path, STOP_PCT, carry_b)
        r.update(split_ret=(c1 + c2) / 2, split_stops=int(c1h) + int(c2h), split_book=(c1 + c2) / 2 * OLD_NOTIONAL / 100)
        # D: new rule. split entry + vol-scaled stop on each half, risk-scaled notional
        d1, d1h = leg_return(full, vstop, CARRY_PCT); d2, d2h = leg_return(b_path, vstop, carry_b)
        r.update(new_ret=(d1 + d2) / 2, new_stops=int(d1h) + int(d2h), new_book=(d1 + d2) / 2 * notional / 100)
        rows.append(r)
    B = pd.DataFrame(rows).set_index("year"); B.round(4).to_csv(TABLES / "rules_backtest.csv")
    out.append(f"\n  Rules backtest {FIRST_YEAR}-{LAST_YEAR} (return on notional %, then book P&L % of capital)")
    for lab, rc, bc, sc in (("A old: 18 Dec, 4% stop, 25% notional", "old_ret", "old_book", "old_stopped"),
                            ("B 18 Dec, vol stop, risk-sized", "vol_ret", "vol_book", "vol_stopped"),
                            ("C split entry, 4% stop, 25% notional", "split_ret", "split_book", "split_stops"),
                            ("D new: split entry, vol stop, risk-sized", "new_ret", "new_book", "new_stops")):
        x, bk = B[rc], B[bc]
        out.append(f"  {lab:42s} notional: mean {x.mean():+.2f}% up {(x > 0).mean():.0%} worst {x.min():+.2f}% | "
                   f"book: mean {bk.mean():+.3f}% sd {bk.std():.3f} mean/sd {bk.mean() / bk.std():.2f} worst {bk.min():+.3f}% | stops {int(B[sc].sum())}")
    out.append(f"  vol stop across years: median {B.vol_stop_pct.median():.2f}%, range {B.vol_stop_pct.min():.2f}-{B.vol_stop_pct.max():.2f}%")
    out.append(f"  risk-sized notional across years: median {B.vol_notional.median():.1f}%, range {B.vol_notional.min():.1f}-{B.vol_notional.max():.1f}%")
    for k in (1.0, 1.5, 2.0):
        res = []
        for y in YEARS:
            st, en = pd.Timestamp(y, *ENTRY), pd.Timestamp(y + 1, *EXIT); full = path_from(s, st, en)
            dec = s[(s.index >= pd.Timestamp(y, 12, 1)) & (s.index <= pd.Timestamp(y, 12, 31))]; bp = full[full.index >= dec.index[-1]]
            stp = k * B.loc[y, "window_sd_pct"]; nt = RISK_PCT / (stp * 100 / (100 + stp)) * 100
            q1, _ = leg_return(full, stp, CARRY_PCT); q2, _ = leg_return(bp, stp, CARRY_PCT * (len(bp) - 1) / (len(full) - 1))
            res.append((q1 + q2) / 2 * nt / 100)
        res = pd.Series(res)
        out.append(f"  sensitivity, rule D with k={k}: book mean {res.mean():+.3f}% mean/sd {res.mean() / res.std():.2f} worst {res.min():+.3f}%")
    n26 = int(B.index.size and np.median([len(path_from(s, pd.Timestamp(y, *ENTRY), pd.Timestamp(y + 1, *EXIT))) - 1 for y in YEARS]))
    sd26 = IMPLIED_VOL_2026 * np.sqrt(n26 / 252); stop26 = STOP_K * sd26; not26 = RISK_PCT / (stop26 * 100 / (100 + stop26)) * 100
    out.append(f"\n  2026 parameters on {IMPLIED_VOL_2026}% implied vol, {n26} business days: window sd {sd26:.2f}%, "
               f"stop {stop26:.2f}% (USD/BRL above entry), notional {not26:.1f}% of book")
    sdr = realized_vol(lr, s.index[-1]) * np.sqrt(n26 / 252)
    out.append(f"  on {realized_vol(lr, s.index[-1]):.1f}% realised vol instead: window sd {sdr:.2f}%, stop {STOP_K * sdr:.2f}%")

    cond.round(3).to_csv(TABLES / "conditioning_by_year.csv")
    text = "\n".join(out)
    (TABLES / "summary_robustness.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
