"""Option pricing and positioning.

Part A - what the market charges (B3 dollar volatility surface, 1 Dec 2026):
  implied move to expiry, risk-neutral probabilities (Breeden-Litzenberger), put/call spread costs.
Part B - who holds what (B3 Daily Bulletin, 2 Dec 2026, open interest by strike):
  parses DOL/WDO option open interest, and estimates the dollars that delta-hedging dealers would need
  to hold if they are SHORT these options (an assumption - the bulletin does not show who holds them).
"""
import re
import numpy as np
import pandas as pd
from scipy.stats import norm
from common import RAW, TABLES, PROC, SPOT_2DEC

F_JAN = 5.6140                       # Jan-27 dollar future, 2 Dec 2026
DELTAS = np.array([1, 5, 10, 25, 37, 50, 63, 75, 90, 95, 99]) / 100     # B3 call-delta columns
SURFACE = {   # B3 "Superfície de volatilidade de dólar", updated 01/12/2026
    "Jan-27": ([23.08, 20.72, 18.78, 16.89, 16.05, 15.42, 14.94, 14.60, 14.33, 14.46, 14.68], 21),
    "Feb-27": ([23.10, 20.75, 18.81, 16.92, 16.08, 15.44, 14.95, 14.60, 14.31, 14.42, 14.60], 40),
}


def black(f, k, v, T, call=True):
    d1 = (np.log(f / k) + 0.5 * v * v * T) / (v * np.sqrt(T)); d2 = d1 - v * np.sqrt(T)
    return f * norm.cdf(d1) - k * norm.cdf(d2) if call else k * norm.cdf(-d2) - f * norm.cdf(-d1)


def part_a():
    out = []
    carry_daily = (F_JAN / SPOT_2DEC) ** (1 / 21)
    for exp, (vols, bd) in SURFACE.items():
        T = bd / 252; f = SPOT_2DEC * carry_daily ** bd; v = np.array(vols) / 100
        ks = f * np.exp(-norm.ppf(DELTAS) * v * np.sqrt(T) + 0.5 * v * v * T)
        o = np.argsort(ks); vol_at = lambda k: np.interp(k, ks[o], v[o])
        dig = lambda k, h=0.002: -(black(f, k + h, vol_at(k + h), T) - black(f, k - h, vol_at(k - h), T)) / (2 * h)
        out.append(f"{exp}: forward {f:.4f}, ATM vol {v[5]:.2%}, 1-sd move {v[5] * np.sqrt(T):.2%}, "
                   f"25d risk reversal {v[3] - v[7]:+.2%} (dollar calls dearer)")
        for k in [5.25, 5.40, 5.80, 5.95]:
            out.append(f"   market-implied P(USD/BRL < {k}) = {1 - dig(k):.1%}")
        if exp == "Feb-27":
            ps = black(f, 5.45, vol_at(5.45), T, False) - black(f, 5.20, vol_at(5.20), T, False)
            cs = black(f, 5.80, vol_at(5.80), T) - black(f, 6.10, vol_at(6.10), T)
            out.append(f"   USD put spread 5.45/5.20 costs {ps:.4f} ({ps / SPOT_2DEC:.2%} of spot), pays up to 0.25 ({0.25 / ps:.1f}x)")
            out.append(f"   USD call spread 5.80/6.10 costs {cs:.4f} ({cs / SPOT_2DEC:.2%} of spot), pays up to 0.30 ({0.30 / cs:.1f}x)")
    return out


def parse_open_interest() -> pd.DataFrame:
    rows = []
    pat = re.compile(r"^(DOL|WDO)([FGH])27([CP])(\d{6})\s+BRBMEF\w+\s+(?:DOL|WDO)\s+\w+\s+FINANCIAL\s+([\d,]+)\s+(-?[\d,]+)")
    for line in open(RAW / "b3_bdi_20261202_dollar_options_oi_lines.txt"):
        m = pat.match(line)
        if m:
            root, mo, cp, k, oi, ch = m.groups()
            rows.append({"contract": root, "expiry": {"F": "4 Jan 2027", "G": "1 Feb 2027", "H": "1 Mar 2027"}[mo],
                         "type": "dollar call" if cp == "C" else "dollar put", "strike": int(k) / 1000,
                         "open_interest": int(oi.replace(",", "")), "change_2dec": int(ch.replace(",", ""))})
    df = pd.DataFrame(rows)
    df["usd_m"] = df.open_interest * df.contract.map({"DOL": 0.05, "WDO": 0.01})   # DOL US$50k, WDO US$10k
    df.to_csv(PROC / "b3_dollar_options_oi_20261202.csv", index=False)
    return df


def part_b(df):
    out = []
    piv = df.pivot_table(index="expiry", columns="type", values="usd_m", aggfunc="sum").round(0)
    out.append("Open interest, US$m:\n" + piv.to_string())
    j = df[df.expiry == "4 Jan 2027"]
    otm_c = j[(j.type == "dollar call") & (j.strike > SPOT_2DEC)].usd_m.sum()
    otm_p = j[(j.type == "dollar put") & (j.strike < SPOT_2DEC)].usd_m.sum()
    out.append(f"4 Jan expiry: out-of-the-money dollar calls US${otm_c:,.0f}m vs puts US${otm_p:,.0f}m ({otm_c / otm_p:.1f}x)")
    by_k = j.pivot_table(index="strike", columns="type", values="usd_m", aggfunc="sum").fillna(0)
    by_k.round(1).to_csv(TABLES / "open_interest_4jan_by_strike.csv")

    # Dealer hedge if dealers are short these options (assumption)
    def vol(k):
        m = np.log(k / F_JAN)
        return 0.154 + (0.30 * m if m > 0 else 0.08 * -m)     # rough fit to the B3 smile
    def net_delta(spot, bd):
        f = spot * F_JAN / SPOT_2DEC; T = bd / 252; tot = 0
        for k, t, u in zip(j.strike, j.type, j.usd_m):
            v = vol(k); d1 = (np.log(f / k) + 0.5 * v * v * T) / (v * np.sqrt(T))
            tot += u * (norm.cdf(d1) if t == "dollar call" else norm.cdf(d1) - 1)
        return tot
    rows = [{"scenario": "2 Dec, spot 5.59", "dealer_usd_hedge_m": net_delta(SPOT_2DEC, 21)}]
    for sp in [5.59, 5.70, 5.85, 6.00]:
        rows.append({"scenario": f"18 Dec, spot {sp:.2f}", "dealer_usd_hedge_m": net_delta(sp, 10)})
    H = pd.DataFrame(rows); H.round(0).to_csv(TABLES / "dealer_hedge_scenarios.csv", index=False)
    out.append("If dealers are short these options, dollars they hold as a hedge (US$m):\n" + H.round(0).to_string(index=False))
    return out


def main():
    out = part_a() + [""] + part_b(parse_open_interest())
    text = "\n".join(out)
    (TABLES / "summary_options.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
