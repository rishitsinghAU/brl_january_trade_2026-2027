"""Build every chart for the article from outputs/tables (run the analysis scripts first).

Design rules: one message per chart, stated in the title; subtitle gives unit, period and direction;
up/right = real stronger; recessive grid; direct labels instead of legends where possible;
colours validated for colour-blind separation (blue #257de0 vs orange #f47230 / red #ec4647).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import TABLES, CHARTS, PROC, ptax, bcb_csv, SPOT_2DEC, STOP_PCT, FIRST_YEAR, LAST_YEAR

BLUE, BLUE_LIGHT, ORANGE, RED = "#257de0", "#cce3fd", "#f47230", "#ec4647"
GREY, GREY_LIGHT, INK, INK_2, GRID = "#b4b4b4", "#e4e4e4", "#191919", "#666666", "#ececec"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                     "axes.spines.top": False, "axes.spines.right": False})
SRC_PRICE = "Source: Banco Central do Brasil (PTAX, SGS series 1). Analysis: Rishit Research."


def frame(title, subtitle, source, size=(8, 5)):
    fig = plt.figure(figsize=size, dpi=200)
    fig.text(0.035, 0.955, title, fontsize=14.5, fontweight="bold", color=INK, va="top")
    fig.text(0.035, 0.885, subtitle, fontsize=9.8, color=INK_2, va="top", linespacing=1.4)
    fig.text(0.035, 0.025, source, fontsize=7.6, color=INK_2, va="bottom")
    return fig


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(CHARTS / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("saved", name)


# 1 ------------------------------------------------------------------------------------------
def chart_season_path():
    P = pd.read_csv(TABLES / "season_paths.csv", index_col=0)
    med, q1, q3 = P.median(axis=1), P.quantile(0.25, axis=1), P.quantile(0.75, axis=1)
    x = np.arange(len(P))
    fig = frame("The real usually strengthens from mid-December to late January",
                f"Change in the real against the US dollar since 1 December, %. Up = real stronger.\n"
                f"Line: median of {P.shape[1]} seasons ({FIRST_YEAR}-04 to {LAST_YEAR}-26). Band: middle half of seasons.",
                SRC_PRICE)
    ax = fig.add_axes([0.075, 0.12, 0.83, 0.66])
    ax.fill_between(x, q1, q3, color=BLUE_LIGHT, linewidth=0)
    ax.plot(x, med, color=BLUE, linewidth=2)
    ax.axhline(0, color="#999999", linewidth=0.8)
    for lab, align in [("18 Dec", "right"), ("27 Jan", "left")]:
        i = list(P.index).index(lab)
        ax.axvline(i, color=INK_2, linewidth=0.9, linestyle=(0, (3, 3)))
        ax.text(i + (-1 if align == "right" else 1), ax.get_ylim()[1] if False else 3.3,
                "Enter" if lab == "18 Dec" else "Exit", ha=align, fontsize=9, color=INK, fontweight="bold")
        ax.text(i + (-1 if align == "right" else 1), 2.9, lab, ha=align, fontsize=8.5, color=INK_2)
    i_e, i_x = list(P.index).index("18 Dec"), list(P.index).index("27 Jan")
    ax.text(i_x - 1.5, med.iloc[i_x] + 0.3, f"Median since 1 Dec: {med.iloc[i_x]:+.1f}%", ha="right", fontsize=8.5, color=INK)
    ax.text(list(P.index).index("26 Dec"), -1.05, "Middle half of seasons", fontsize=8, color=INK_2)
    ticks = ["01 Dec", "15 Dec", "01 Jan", "15 Jan", "01 Feb"]
    ax.set_xticks([list(P.index).index(t) for t in ticks]); ax.set_xticklabels([t.lstrip("0") for t in ticks])
    ax.set_ylim(-4, 4); ax.set_xlim(0, len(P) - 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    grid(ax)
    save(fig, "01_season_path")


# 2 ------------------------------------------------------------------------------------------
def chart_years():
    W = pd.read_csv(TABLES / "window_by_year.csv", index_col=0)
    W = W.iloc[::-1]
    n_up = (W.window_pct > 0).sum()
    fig = frame(f"{n_up} of {len(W)} windows gained. Three of five losses were Brazilian",
                "Change in the real against the US dollar from 18 December to 27 January, %. Right = real stronger.\n"
                "EM-wide = the Fed's emerging-market dollar index fell 1% or more in the same window.", SRC_PRICE, size=(8, 7.2))
    ax = fig.add_axes([0.13, 0.08, 0.8, 0.74])
    y = np.arange(len(W))
    cols = [BLUE if v > 0 else RED for v in W.window_pct]
    ax.barh(y, W.window_pct, color=cols, height=0.68)
    ax.axvline(0, color="#999999", linewidth=0.8)
    mean = W.window_pct.mean()
    ax.axvline(mean, color=INK_2, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(mean + 0.1, len(W) - 0.3, f"Average {mean:+.1f}%", fontsize=8.5, color=INK, va="bottom")
    for yi, (yr, r) in zip(y, W.iterrows()):
        if r.window_pct < 0:
            ax.text(0.15, yi, r.cause_if_lost, va="center", fontsize=8.2, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
            ax.text(r.window_pct - 0.12, yi, f"{r.window_pct:.1f}%", va="center", ha="right", fontsize=7.8, color=INK_2)
    ax.set_yticks(y); ax.set_yticklabels([f"{yr}-{str(yr + 1)[2:]}" for yr in W.index], fontsize=8.3)
    ax.set_xlim(-7.5, 8.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    grid(ax, "x")
    save(fig, "02_year_by_year")


# 3 ------------------------------------------------------------------------------------------
def chart_placebo():
    PL = pd.read_csv(TABLES / "placebo_windows.csv")
    ours = (PL.month == 12) & (PL.day == 18)
    fig = frame("Of 24 start dates, 18 December has the best record",
                "Average change in the real against the US dollar over the next 26 business days, %, 2003-2025.\n"
                "Up = real stronger. 18 March comes close, so treat the gap as modest.", SRC_PRICE)
    ax = fig.add_axes([0.075, 0.15, 0.89, 0.62])
    x = np.arange(len(PL))
    ax.bar(x, PL.mean_pct, color=[BLUE if o else GREY for o in ours], width=0.68)
    ax.axhline(0, color="#999999", linewidth=0.8)
    i = int(np.where(ours)[0][0]); r = PL[ours].iloc[0]
    ax.annotate(f"{r.mean_pct:+.1f}%\nstronger in {r.win_rate:.0%}\nof years", (i, r.mean_pct), xytext=(-6, 4),
                textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=INK)
    j = PL.mean_pct.drop(index=i).idxmax()
    ax.text(j, PL.mean_pct[j] + 0.08, f"{PL.mean_pct[j]:+.1f}%", ha="center", fontsize=8, color=INK_2)
    ax.set_xticks(x); ax.set_xticklabels([s.replace(" ", "\n") for s in PL.start], fontsize=7.2)
    ax.set_ylim(-2.1, 2.3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}%" if v else "0"))
    grid(ax)
    save(fig, "03_placebo_start_dates")


# 4 ------------------------------------------------------------------------------------------
def chart_peers():
    PE = pd.read_csv(TABLES / "peers_window.csv", index_col=0)
    m, w = PE.mean(), (PE > 0).mean()
    order = m.sort_values().index
    fig = frame("The year-end rally is Brazilian, not emerging-market-wide",
                "Average change against the US dollar from 18 December to 27 January, %, seasons 2006-07 to 2025-26.\n"
                "Right = currency stronger.",
                "Sources: Banco Central do Brasil (PTAX); Federal Reserve via FRED (DEXMXUS, DEXSFUS, DTWEXEMEGS). Analysis: Rishit Research.",
                size=(8, 4.2))
    ax = fig.add_axes([0.27, 0.14, 0.62, 0.6])
    y = np.arange(len(order))
    ax.barh(y, m[order], color=[BLUE if k == "Brazilian real" else GREY for k in order], height=0.6)
    ax.axvline(0, color="#999999", linewidth=0.8)
    for yi, k in zip(y, order):
        v = m[k]
        ax.text(max(v, 0) + 0.06, yi, f"{v:+.1f}%  (stronger in {w[k]:.0%} of years)",
                va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=9)
    ax.set_xlim(-2.2, 3.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    grid(ax, "x")
    save(fig, "04_peers")


# 5 ------------------------------------------------------------------------------------------
def chart_flows():
    F = pd.read_csv(TABLES / "flows_by_month.csv", index_col=0)
    months = list(F.index)
    fig = frame("Dividends leave in December. Foreign money returns in January",
                "Average monthly FX flow through Brazil's financial channel, US$ billion, 2011-2025.\n"
                "Below zero = money leaving Brazil.",
                "Source: Banco Central do Brasil, SGS series 29562 and 29564. Analysis: Rishit Research.")
    panels = [("Dividends, interest & other income sent abroad", ORANGE),
              ("Foreign investment", BLUE)]
    for p, (col, colour) in enumerate(panels):
        ax = fig.add_axes([0.075 + p * 0.47, 0.13, 0.42, 0.6])
        v = F[col].values
        hi = [m in ("Dec", "Jan") for m in months]
        ax.bar(range(12), v, color=[colour if h else GREY_LIGHT for h in hi], width=0.68)
        ax.axhline(0, color="#999999", linewidth=0.8)
        for i, (m, val) in enumerate(zip(months, v)):
            if m in ("Dec", "Jan"):
                ax.text(i, val + (0.35 if val >= 0 else -0.35), f"{val:+.1f}", ha="center",
                        va="bottom" if val >= 0 else "top", fontsize=8.5, color=INK, fontweight="bold")
        ax.set_title(col, fontsize=9.5, color=INK, loc="left", pad=8)
        ax.set_xticks(range(12)); ax.set_xticklabels([m[0] for m in months], fontsize=8)
        ax.set_ylim(-11, 12)
        if p == 1:
            ax.set_yticklabels([])
        grid(ax)
    save(fig, "05_flows_by_month")


# 6 ------------------------------------------------------------------------------------------
def chart_open_interest():
    K = pd.read_csv(TABLES / "open_interest_4jan_by_strike.csv", index_col=0)
    K = K[(K.sum(axis=1) >= 40) & (K.index >= 5.15) & (K.index <= 6.5)]
    calls, puts = K.get("dollar call", 0), K.get("dollar put", 0)
    tot_c = pd.read_csv(PROC / "b3_dollar_options_oi_20261202.csv")
    j = tot_c[tot_c.expiry == "4 Jan 2027"]
    oc = j[(j.type == "dollar call") & (j.strike > SPOT_2DEC)].usd_m.sum() / 1000
    op = j[(j.type == "dollar put") & (j.strike < SPOT_2DEC)].usd_m.sum() / 1000
    fig = frame(f"Bets on a weaker real outweigh the reverse {oc / op:.0f} to 1 into 4 January",
                f"Open interest in B3 dollar options expiring 4 Jan 2027, by strike, US$ million, 2 Dec 2026.\n"
                f"Out of the money: dollar calls US${oc:.1f}bn vs dollar puts US${op:.1f}bn. Strikes with under US$40m left out.",
                "Source: B3 Daily Bulletin no. 229, 2 Dec 2026 (DOL and WDO options). Analysis: Rishit Research.", size=(8, 6.4))
    ax = fig.add_axes([0.12, 0.1, 0.8, 0.66])
    y = K.index.values
    ax.barh(y, calls, height=0.032, color=ORANGE)
    ax.barh(y, -puts, height=0.032, color=BLUE)
    ax.axvline(0, color="#999999", linewidth=0.8)
    ax.axhspan(5.85, 6.0, color="#f6f6f6", zorder=0)
    ax.text(-2450, 5.925, "If dealers sold these calls, their hedging\ncould speed up a move between 5.85 and 6.00",
            fontsize=7.8, color=INK_2, va="center")
    for lvl, lab, ls in [(SPOT_2DEC, f"Spot {SPOT_2DEC:.2f}", "-"),
                         (5.60 * (1 + STOP_PCT / 100), f"Our stop if entered at 5.60 ({5.60 * 1.04:.2f})", (0, (3, 3)))]:
        ax.axhline(lvl, color=INK_2, linewidth=0.9, linestyle=ls)
        ax.text(2450, lvl + 0.012, lab, ha="right", fontsize=8, color=INK)
    ax.scatter([180], [6.635], marker="s", s=60, color=ORANGE, clip_on=False)
    ax.text(260, 6.635, "Dollar calls: pay if the real weakens", color=INK, fontsize=8.5, fontweight="bold", va="center")
    ax.scatter([-180], [6.635], marker="s", s=60, color=BLUE, clip_on=False)
    ax.text(-260, 6.635, "Dollar puts: pay if the real strengthens", color=INK, fontsize=8.5, fontweight="bold", ha="right", va="center")
    ax.set_xlim(-2500, 2500); ax.set_ylim(5.12, 6.56)
    ax.set_yticks(np.arange(5.2, 6.51, 0.1)); ax.set_yticklabels([f"{v:.2f}" for v in np.arange(5.2, 6.51, 0.1)])
    ax.set_ylabel("Strike, USD/BRL (higher = weaker real)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):,.0f}"))
    grid(ax, "x")
    save(fig, "06_open_interest_4jan")


# 7 ------------------------------------------------------------------------------------------
def chart_price_leads_flow():
    s = ptax(); daily = bcb_csv("bcb_sgs_13961_flow_total_daily.csv", daily=True)
    pr, fl = [], []
    for y in range(2008, LAST_YEAR + 1):
        w = s[(s.index >= f"{y}-12-01") & (s.index <= f"{y + 1}-01-31")].iloc[:40]
        pr.append(pd.Series((w.iloc[0] / w - 1).values * 100))
        d = daily[(daily.index >= f"{y}-12-01") & (daily.index <= f"{y + 1}-01-31")].iloc[:40]
        fl.append(pd.Series(d.values.cumsum() / 1000))
    P, Fm = pd.concat(pr, axis=1).mean(axis=1), pd.concat(fl, axis=1).mean(axis=1)
    fig = frame("The real turns before the money does",
                "Averages over seasons 2008-09 to 2025-26, by business day after 1 December.\n"
                "Top: change in the real since 1 Dec, % (up = stronger). Bottom: cumulative FX flow since 1 Dec, US$ billion.",
                "Source: Banco Central do Brasil (PTAX; SGS series 13961). Analysis: Rishit Research.", size=(8, 5.6))
    a1 = fig.add_axes([0.1, 0.5, 0.84, 0.28]); a2 = fig.add_axes([0.1, 0.15, 0.84, 0.28], sharex=a1)
    a1.plot(P.index, P.values, color=BLUE, linewidth=2); a2.plot(Fm.index, Fm.values, color=ORANGE, linewidth=2)
    for ax, ser, lab in [(a1, P, "real weakest"), (a2, Fm, "flows lowest")]:
        i = int(ser.idxmin())
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.axvline(i, color=INK_2, linewidth=0.9, linestyle=(0, (3, 3)))
        ax.annotate(f"Day {i}: {lab}", (i, ser.min()), xytext=(6, -2), textcoords="offset points",
                    fontsize=8.3, color=INK, va="top")
        grid(ax)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.1f}%" if v else "0"))
    a2.set_yticks([0, -2, -4, -6, -8, -10])
    a2.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    plt.setp(a1.get_xticklabels(), visible=False)
    a2.set_xlabel("Business days after 1 December (day 11 is about 16 Dec, day 23 is about New Year)")
    save(fig, "07_price_leads_flow")


# 8 ------------------------------------------------------------------------------------------
def chart_walk_forward():
    WF = pd.read_csv(TABLES / "walk_forward.csv", index_col=0)
    ours = WF.picked_start.str.startswith("12-")
    n_e, n_l = (~ours).sum(), ours.sum()
    up_e, up_l = int((WF.picked_result_pct[~ours] > 0).sum()), int((WF.picked_result_pct[ours] > 0).sum())
    fig = frame("A 10-year seasonal search found this window only in 2020",
                "Each year, the best 40-day window in the previous 10 years, traded in that year. Change in the real, %.\n"
                "Up = real stronger. Blue: the search picked a mid-December start. Grey: it picked another date.",
                SRC_PRICE, size=(8, 4.8))
    ax = fig.add_axes([0.085, 0.16, 0.88, 0.6])
    x = np.arange(len(WF))
    ax.bar(x, WF.picked_result_pct, color=[BLUE if o else GREY for o in ours], width=0.66)
    ax.axhline(0, color="#999999", linewidth=0.8)
    for xi, (yr, r) in zip(x, WF.iterrows()):
        lab = pd.Timestamp(f"2001-{r.picked_start}").strftime("%-d %b")
        yv = r.picked_result_pct
        ax.text(xi, yv + (0.35 if yv > 0 else -0.35), lab, ha="center", va="bottom" if yv > 0 else "top", fontsize=7.4, color=INK_2)
    ax.text(3, 7.6, f"{n_e} years, other start dates: {up_e} of {n_e} gained", ha="center", fontsize=8.6, color=INK)
    ax.text(n_e + n_l / 2 - 0.5, 7.6, f"{n_l} years, mid-December: {up_l} of {n_l} gained", ha="center", fontsize=8.6, color=INK)
    ax.axvline(n_e - 0.5, color=INK_2, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.set_xticks(x); ax.set_xticklabels([str(y) for y in WF.index], fontsize=8)
    ax.set_ylim(-11, 9); ax.set_yticks([-8, -4, 0, 4, 8])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    grid(ax)
    save(fig, "08_walk_forward")


# 9 ------------------------------------------------------------------------------------------
def chart_pre_move():
    Cd = pd.read_csv(TABLES / "conditioning_by_year.csv", index_col=0)
    s = ptax(); now = (s[s.index <= "2026-09-30"].iloc[-1] / s.iloc[-1] - 1) * 100
    fig = frame("After a big fall since September, the window has usually paid",
                "x: change in the real from 30 September to 18 December, %. y: change from 18 December to 27 January, %.\n"
                f"Each dot is one season, 2003-04 to 2025-26. Dashed line: 2026 so far ({now:+.1f}% to {s.index[-1]:%-d %b}).",
                SRC_PRICE, size=(8, 5.2))
    ax = fig.add_axes([0.1, 0.13, 0.85, 0.64])
    med = Cd.pre_0930.median()
    ax.axvspan(-20, med, color=BLUE_LIGHT, alpha=0.5, linewidth=0)
    cols = [BLUE if v > 0 else RED for v in Cd.window_pct]
    ax.scatter(Cd.pre_0930, Cd.window_pct, s=46, color=cols, edgecolor="white", linewidth=1.5, zorder=3)
    for yr in [2008, 2014, 2020, 2015, 2013, 2019, 2009]:
        r = Cd.loc[yr]; ax.annotate(f"{yr}-{str(yr + 1)[2:]}", (r.pre_0930, r.window_pct), xytext=(5, 3),
                                    textcoords="offset points", fontsize=7.6, color=INK_2)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.axvline(now, color=INK, linewidth=1.1, linestyle=(0, (4, 3)))
    lo, hi = Cd.window_pct[Cd.pre_0930 < med], Cd.window_pct[Cd.pre_0930 >= med]
    ax.text(-19.3, -6.4, f"Shaded: the {len(lo)}\nbigger falls. Average\n{lo.mean():+.1f}%, {int((lo > 0).sum())} of {len(lo)} gained",
            fontsize=8.5, color=INK, va="bottom")
    ax.text(now + 0.3, 7.6, "2026", fontsize=8.5, color=INK, fontweight="bold", va="top")
    ax.text(11.6, 7.4, f"The other 12: average {hi.mean():+.1f}%,\n{int((hi > 0).sum())} of {len(hi)} gained",
            fontsize=8.5, color=INK, va="top", ha="right")
    ax.set_xlim(-20, 12); ax.set_ylim(-7, 8)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    grid(ax, "both")
    save(fig, "09_pre_move")


# 10 -----------------------------------------------------------------------------------------
def chart_flow_calendar():
    cal = pd.read_csv(TABLES / "flow_calendar.csv", index_col=0).drop(index="Window")
    x = np.arange(len(cal)); w = 0.36
    fig = frame("Flows look close to normal; the risk sits in early January",
                "Net FX flow into Brazil by week, US$ billion (+ = dollars in). Grey: median season 2008-09 to 2025-26,\n"
                "whisker = middle half. Blue: this year's estimate, whisker = bad-to-good range (judgement).",
                "Sources: Banco Central do Brasil (SGS 13961, balance of payments); company notices; analysis: Rishit Research.", size=(8, 5.2))
    ax = fig.add_axes([0.085, 0.14, 0.88, 0.62])
    ax.bar(x - w / 2 - 0.01, cal.normal_median, width=w, color=GREY)
    ax.errorbar(x - w / 2 - 0.01, cal.normal_median, yerr=[cal.normal_median - cal.normal_q25, cal.normal_q75 - cal.normal_median],
                fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
    ax.bar(x + w / 2 + 0.01, cal.this_year_central, width=w, color=BLUE)
    ax.errorbar(x + w / 2 + 0.01, cal.this_year_central, yerr=[cal.this_year_central - cal.this_year_bad, cal.this_year_good - cal.this_year_central],
                fmt="none", ecolor=BLUE, elinewidth=1, capsize=3)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.annotate("Petrobras pays\nforeign holders", (1 + w / 2, cal.this_year_central.iloc[1]), xytext=(1.38, -5.45), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax.annotate("Option expiry 4 Jan;\nresidents and backlog\nset the bad case", (2 + w / 2, cal.this_year_bad.iloc[2]), xytext=(3.35, -4.4),
                fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax.text(0.02, 0.96, "Normal year", transform=ax.transAxes, fontsize=8.5, color=INK_2, va="top")
    ax.text(0.02, 0.90, "This year", transform=ax.transAxes, fontsize=8.5, color=BLUE, va="top", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(cal.index)
    ax.set_ylim(-5.8, 2.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    grid(ax)
    save(fig, "10_flow_calendar")


# 11 -----------------------------------------------------------------------------------------
def chart_bank_absorption():
    F = pd.read_csv(TABLES / "flow_identity_monthly.csv", index_col=0, parse_dates=True)
    D = F[F.index.month == 12]
    yrs = D.index.year
    x = np.arange(len(D)); w = 0.62
    fig = frame("Bank balance sheets absorb December's outflow",
                "Each December, US$ billion. Dot: net client FX flow (+ = dollars in). Blue: change in banks' spot dollar\n"
                "position (down = banks go short). Orange: central bank spot sales (down) or purchases (up).",
                "Sources: Banco Central do Brasil (SGS 11042, 21195; FX intervention history). Analysis: Rishit Research.", size=(8, 5.2))
    ax = fig.add_axes([0.085, 0.13, 0.88, 0.63])
    ax.bar(x, D.dbank, width=w, color=BLUE)
    bottom = np.where(np.sign(D.bcb_spot) == np.sign(D.dbank), D.dbank, 0)
    ax.bar(x, D.bcb_spot, width=w, bottom=bottom, color=ORANGE)
    ax.scatter(x, D.flow, s=26, color=INK, zorder=3)
    ax.axhline(0, color="#999999", linewidth=0.8)
    i24 = list(yrs).index(2024)
    ax.annotate("2024: the central bank\nsold US$19.8bn spot", (i24 - 0.33, -17), xytext=(i24 - 6.6, -23), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax.text(0.02, 0.10, "Banks' position", transform=ax.transAxes, fontsize=8.5, color=BLUE, fontweight="bold")
    ax.text(0.02, 0.04, "Central bank spot operations", transform=ax.transAxes, fontsize=8.5, color=ORANGE, fontweight="bold")
    ax.text(0.98, 0.95, "Banks went more short in 18 of 18 Decembers", transform=ax.transAxes, fontsize=8.5, color=INK_2, ha="right", va="top")
    ax.set_xticks(x); ax.set_xticklabels([f"{y % 100:02d}" for y in yrs])
    ax.set_xlabel("December of year (2008 to 2025)", fontsize=8.5)
    ax.set_ylim(-29, 6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    grid(ax)
    save(fig, "11_bank_absorption")


# 12 -----------------------------------------------------------------------------------------
def chart_vol_vs_implied():
    V = pd.read_csv(TABLES / "realized_vol_window_two_sources.csv")
    IV = 15.44
    x = np.arange(len(V)); above = V.ny_noon > IV
    fig = frame("Options charge for a spike that rarely comes in this window",
                "Realised volatility of USD/BRL from 18 December to 27 January each year, New York noon rates, annualised %.\n"
                "Dashed: B3 implied volatility, February 2027 expiry, on 1 Dec 2026 (15.44%). Dotted: realised median (11.2%).",
                "Sources: FRED (DEXBZUS), B3 reference volatility surface. Analysis: Rishit Research.", size=(8, 5.2))
    ax = fig.add_axes([0.085, 0.13, 0.88, 0.63])
    ax.bar(x, V.ny_noon, width=0.62, color=np.where(above, ORANGE, BLUE))
    ax.axhline(IV, color=INK, linewidth=1.2, linestyle="--")
    ax.text(6.0, IV + 0.6, "Implied 15.44%", ha="left", fontsize=8.5, color=INK)
    ax.axhline(V.ny_noon.median(), color=INK_2, linewidth=0.8, linestyle=":")
    ax.text(0.98, 0.95, "Above implied in 5 of 23 years", transform=ax.transAxes, fontsize=8.5, color=ORANGE, fontweight="bold", va="top", ha="right")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(y) % 100:02d}" for y in V.year])
    ax.set_xlabel("Season starting December of year (2003 to 2025)", fontsize=8.5)
    ax.set_ylim(0, max(V.ny_noon.max() * 1.08, 20))
    grid(ax)
    save(fig, "12_vol_vs_implied")


if __name__ == "__main__":
    chart_season_path(); chart_years(); chart_placebo(); chart_peers()
    chart_flows(); chart_open_interest(); chart_price_leads_flow()
    chart_walk_forward(); chart_pre_move(); chart_flow_calendar(); chart_bank_absorption(); chart_vol_vs_implied()
