# Long the real into January: data and code

Code and data behind the Rishit Research piece on the Brazilian real's year-end pattern.
Everything here is reproducible from a dated data snapshot (PTAX to 7 December 2026).

**Paper trade. Not investment advice.** The window was fixed before the backtest was run. The stop rule was revised on 8 December (test 21) and the change is logged.

## The claim being tested
From 18 December to 27 January, the Brazilian real has strengthened against the US dollar in
18 of the last 23 years (2003-04 to 2025-26), by 1.9% on average (t = 2.61, p = 0.016).

## Reproduce everything
```bash
pip install -r requirements.txt
cd src
python run_all.py          # all analyses + all charts, about 30 seconds
```
Results go to `outputs/tables/` and charts to `outputs/charts/` (PNG and SVG).
`python fetch_data.py` refreshes the automatic sources. Do this only if you want newer data,
because it changes the numbers.

## Sign convention
In every output, **positive = the real got stronger against the dollar**. Raw USD/BRL quotes
(where higher = weaker real) appear only inside `src/common.py`, and on the strike axis of
chart 6, which is labelled.

## Files
| File | What it does |
|---|---|
| `src/common.py` | Data loaders, trade window definition (18 Dec to 27 Jan), sign convention |
| `src/window_study.py` | Year-by-year results, December/January split, 24 placebo start dates, peer currencies, instrument comparison |
| `src/flows.py` | Central bank FX-flow data: what makes December different, and whether flow size predicts the result |
| `src/options.py` | B3 volatility surface (implied move, market-implied probabilities, spread costs); B3 open interest by strike; dealer-hedge scenarios |
| `src/extras.py` | Realised volatility in the window, December 2024 episode, new-minister windows |
| `src/mechanism.py` | Losing-year classification, trade vs financial flows, carry tests (rate gap, carry per unit of volatility) |
| `src/robustness.py` | Tests 16-21: move before entry, election years, Fed hikes, peso hedge, walk-forward seasonal search, entry vol, vol-scaled stop and split entry |
| `src/capital_owners.py` | Tests 22-26: remittances by investor type, exporter conversion, foreign portfolio flows by month, central bank line auctions |
| `src/residents_offshore.py` | Test 28: residents' offshore assets and flows |
| `src/flow_calendar.py` | Test 29: week-by-week flow calendar for the window, normal year vs this year |
| `src/onshore_dollar.py` | Tests 30-34: onshore dollar curve from swap auctions, line auctions re-benchmarked, banks' spot position and the flow identity, price vs flow timing, options aligned to the trade's dates |
| `src/options_history.py` | Test 37: dollar-option open interest skew on the same date in 2023, 2024 and 2025 (needs the B3 price-report XMLs, not included; output in outputs/tables/option_oi_history.csv) |
| `src/charts.py` | All twelve charts |
| `src/fetch_data.py` | Refreshes PTAX and FRED data |
| `RESULTS.md` | Every headline number, as produced by the code |
| `TESTS_LOG.md` | Everything that was tested, including what was dropped |

## Data
| Source | Series | File in `data/raw/` |
|---|---|---|
| Banco Central do Brasil | PTAX USD/BRL, SGS 1 (daily, 2003-2026) | `ptax_*.json` |
| Banco Central do Brasil | FX flow total, SGS 11042 (monthly) and 13961 (daily) | `bcb_sgs_11042_*`, `bcb_sgs_13961_*` |
| Banco Central do Brasil | Banks' FX position, SGS 21195 | `bcb_sgs_21195_*` |
| Banco Central do Brasil | Financial-channel flows: services, income, domestic capital, foreign capital, SGS 29561-29564 | `bcb_sgs_2956*` |
| Banco Central do Brasil | Selic target, SGS 432 | `selic_*.json` |
| Federal Reserve (FRED) | DEXMXUS, DEXSFUS, DTWEXEMEGS, DTWEXBGS, DEXBZUS, DGS10, DGS30, DFF, IR3TIB01MXM156N, IR3TIB01ZAM156N | `*.csv` |
| B3 | Daily Bulletin no. 229 (2 Dec 2026), dollar option open-interest lines | `b3_bdi_20261202_dollar_options_oi_lines.txt` |
| B3 | Dollar volatility surface, 1 Dec 2026 | hard-coded in `src/options.py` (with source note) |

The BCB flow series were exported by hand from the SGS website (https://www3.bcb.gov.br/sgspub).
The full B3 bulletin PDF (482 pages) is not included. The file keeps only the dollar-option lines
extracted with `pdftotext -layout`.

## Charts
1. `01_season_path`: the real usually strengthens from mid-December to late January
2. `02_year_by_year`: 18 of 23 windows gained; three of five losses were Brazil-specific
3. `03_placebo_start_dates`: of 24 start dates through the year, 18 December has the best record
4. `04_peers`: the pattern is Brazilian, not emerging-market-wide
5. `05_flows_by_month`: dividends leave in December; foreign money returns in January
6. `06_open_interest_4jan`: bets on a weaker real outweigh the reverse about 7 to 1 into 4 January
7. `07_price_leads_flow`: the real turns before the flows do
8. `08_walk_forward`: a 10-year seasonal search found this window only in 2020
9. `09_pre_move`: after a big fall since September, the window has usually paid
10. `10_flow_calendar`: this year's window flows look close to normal; the risk sits in early January
11. `11_bank_absorption`: bank balance sheets absorb December's outflow
12. `12_vol_vs_implied`: options charge for a spike that rarely comes in this window

## Known limits
- 23 observations. Statistically significant, but a small sample.
- Walk-forward (test 20): a rolling 10-year search picks this window only from 2020. Results before 2020 are in-sample evidence.
- The vol-scaled stop is backtested with realised vol, because there is no free history of Brazilian implied vol.
- The size of December's outflow does **not** predict the January result (see `RESULTS.md`).
  Tests 30-36 (`src/onshore_dollar.py`) show how the outflow is financed: banks' spot positions
  and central bank operations account for it month by month. B3 positions by investor type have no
  free history, so the role of foreign long-dollar positions is reasoned, and untested.
- B3's open-interest data does not show who holds the options. The dealer-hedge figures assume
  dealers are short, which is common but unverified.
- Carry is approximated from one futures snapshot (2 Dec 2026).
- Losing years are classified by whether the EM dollar index also fell (threshold set after seeing the data; see TESTS_LOG.md).
- Carry tests use policy and three-month rates, not forward-implied carry.
