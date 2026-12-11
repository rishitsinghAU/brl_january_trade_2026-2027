"""Run every analysis and rebuild every chart from the dated data snapshot."""
import window_study, flows, options, extras, mechanism, robustness, capital_owners, residents_offshore, flow_calendar, onshore_dollar, charts

if __name__ == "__main__":
    for step in (window_study.main, flows.main, options.main, extras.main, mechanism.main, robustness.main, capital_owners.main, residents_offshore.main, flow_calendar.main, onshore_dollar.main):
        print("\n" + "=" * 70); step()
    print("\n" + "=" * 70)
    for f in (charts.chart_season_path, charts.chart_years, charts.chart_placebo, charts.chart_peers,
              charts.chart_flows, charts.chart_open_interest, charts.chart_price_leads_flow,
              charts.chart_walk_forward, charts.chart_pre_move, charts.chart_flow_calendar, charts.chart_bank_absorption, charts.chart_vol_vs_implied):
        f()
