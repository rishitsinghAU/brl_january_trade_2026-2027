"""Shared loaders and the trade-window definition.

Sign convention used everywhere in outputs: POSITIVE = the real got STRONGER against the dollar
(i.e. USD/BRL fell). Raw USD/BRL quotes are only used inside this module.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
CHARTS = ROOT / "outputs" / "charts"
for p in (PROC, TABLES, CHARTS):
    p.mkdir(parents=True, exist_ok=True)

# Trade window, fixed before the backtest was run (3 Dec 2026)
ENTRY = (12, 18)   # 18 December
EXIT = (1, 27)     # 27 January of the following year
FIRST_YEAR, LAST_YEAR = 2003, 2025   # entry years covered by daily PTAX
CARRY_PCT = 0.65   # forward carry over the ~40-day window, from the 2 Dec 2026 Jan-27 future (5.6140 vs 5.5872 spot)

# Spot and trade parameters at time of writing
SPOT_2DEC = 5.5872
STOP_PCT = 4.0


def ptax() -> pd.Series:
    """Daily USD/BRL PTAX selling rate, BCB SGS series 1 (BRL per USD)."""
    files = sorted(RAW.glob("ptax_*.json"))
    df = pd.concat(pd.DataFrame(json.load(open(f))) for f in files)
    s = pd.Series(df["valor"].astype(float).values, index=pd.to_datetime(df["data"], dayfirst=True))
    return s.sort_index()[~s.sort_index().index.duplicated()]


def fred(series_id: str) -> pd.Series:
    d = pd.read_csv(RAW / f"{series_id}.csv")
    d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"])
    return d.set_index("date")["v"].pipe(pd.to_numeric, errors="coerce").dropna()


def bcb_csv(name: str, daily: bool = False) -> pd.Series:
    """BCB SGS CSV export (semicolon-separated, thousands commas, trailing 'Source' line). US$ million."""
    d = pd.read_csv(RAW / name, sep=";", skipfooter=1, engine="python")
    d.columns = ["date", "v"]
    d["v"] = d["v"].astype(str).str.replace(",", "", regex=False).astype(float)
    d["date"] = pd.to_datetime(d["date"], format="%d/%m/%Y" if daily else "%m/%Y")
    return d.set_index("date")["v"]


def value_on_or_before(s: pd.Series, date) -> float:
    w = s[s.index <= pd.Timestamp(date)]
    return w.iloc[-1] if len(w) else np.nan


def real_change(s: pd.Series, start, end) -> float:
    """% change in the REAL vs the dollar between two dates (positive = real stronger).
    Works for any series quoted as local currency per USD."""
    a, b = value_on_or_before(s, start), value_on_or_before(s, end)
    if np.isnan(a) or np.isnan(b):
        return np.nan
    return (a / b - 1) * 100


def window_change(s: pd.Series, year: int, entry=ENTRY, exit=EXIT) -> float:
    start = pd.Timestamp(year, *entry)
    w = s[s.index <= start]
    if len(w) == 0 or w.index[-1] < start - pd.Timedelta(days=10):
        return np.nan
    return real_change(s, start, pd.Timestamp(year + 1, *exit))
