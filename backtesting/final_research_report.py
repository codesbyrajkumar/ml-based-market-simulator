
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


REPORTS = Path("reports")

FINAL_RAW = REPORTS / "final_strategy_validation_raw.csv"
FINAL_SUMMARY = REPORTS / "final_strategy_validation_summary.csv"
FINAL_SCENARIO = REPORTS / "final_strategy_validation_by_scenario.csv"
ADVERSE = REPORTS / "adverse_selection.csv"

OUTPUT = REPORTS / "final_research_report.html"


def load_data():
    required = [FINAL_RAW, FINAL_SUMMARY, FINAL_SCENARIO, ADVERSE]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Missing report file: {path}")

    return {
        "raw": pd.read_csv(FINAL_RAW),
        "summary": pd.read_csv(FINAL_SUMMARY),
        "scenario": pd.read_csv(FINAL_SCENARIO),
        "adverse": pd.read_csv(ADVERSE),
    }


def html_table(dataframe, digits=3):
    return dataframe.to_html(
        index=False,
        border=0,
        classes="data-table",
        float_format=lambda value: f"{value:,.{digits}f}",
    )


def create_performance_chart(summary):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Mean P&L", "Mean Sharpe Ratio"),
    )

    for strategy in summary["strategy"]:
        row = summary[summary["strategy"] == strategy]

        fig.add_trace(
            go.Bar(
                x=[strategy],
                y=row["mean_pnl"],
                name=strategy,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Bar(
                x=[strategy],
                y=row["mean_sharpe"],
                name=strategy,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title="Overall Strategy Performance",
        template="plotly_dark",
        height=450,
    )

    return fig


def create_scenario_chart(scenario):
    fig = px.bar(
        scenario,
        x="scenario",
        y="mean_pnl",
        color="strategy",
        barmode="group",
        title="Mean P&L by Market Scenario",
        template="plotly_dark",
    )

    fig.update_layout(height=450)
    return fig


def create_risk_chart(summary):
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Mean Maximum Drawdown",
            "Mean Maximum Inventory",
        ),
    )

    for strategy in summary["strategy"]:
        row = summary[summary["strategy"] == strategy]

        fig.add_trace(
            go.Bar(
                x=[strategy],
                y=row["mean_drawdown"],
                name=strategy,
                showlegend=False,
            ),
            row=1,
            col=1,
        )

        fig.add_trace(
            go.Bar(
                x=[strategy],
                y=row["mean_max_inventory"],
                name=strategy,
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        title="Strategy Risk Comparison",
        template="plotly_dark",
        height=450,
    )

    return fig


def create_scenario_sharpe_chart(scenario):
    fig = px.bar(
        scenario,
        x="scenario",
        y="mean_sharpe",
        color="strategy",
        barmode="group",
        title="Mean Sharpe Ratio by Scenario",
        template="plotly_dark",
    )

    fig.update_layout(height=450)
    return fig


def create_adverse_selection_chart(adverse):
    fig = px.line(
        adverse,
        x="horizon",
        y="weighted_average_markout",
        color="strategy",
        markers=True,
        title="Weighted Average Markout by Horizon",
        labels={
            "horizon": "Future event horizon",
            "weighted_average_markout": "Markout (ticks)",
        },
        template="plotly_dark",
    )

    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(height=450)

    return fig


def create_spread_capture_chart(adverse):
    fig = px.bar(
        adverse,
        x="strategy",
        y="average_spread_capture",
        color="strategy",
        title="Average Spread Capture",
        template="plotly_dark",
    )

    fig.update_layout(height=400)
    return fig


def create_report():
    data = load_data()

    raw = data["raw"]
    summary = data["summary"]
    scenario = data["scenario"]
    adverse = data["adverse"]

    # Aggregate adverse-selection observations by strategy and horizon.
    adverse_summary = (
        adverse.groupby(["strategy", "horizon"], as_index=False)
        .agg({
            "total_fills": "sum",
            "spread_capture": "mean",
            "average_spread_capture": "mean",
            "total_markout": "mean",
            "weighted_average_markout": "mean",
            "adverse_selection_loss": "mean",
            "favorable_markout_gain": "mean",
            "negative_fill_ratio": "mean",
        })
    )

    performance_chart = create_performance_chart(summary)
    scenario_chart = create_scenario_chart(scenario)
    risk_chart = create_risk_chart(summary)
    sharpe_chart = create_scenario_sharpe_chart(scenario)
    markout_chart = create_adverse_selection_chart(adverse)
    spread_chart = create_spread_capture_chart(adverse)

    basic = summary[summary["strategy"] == "basic"].iloc[0]
    as_strategy = summary[
        summary["strategy"] == "avellaneda_stoikov"
    ].iloc[0]

    winner = (
        "Basic Market Maker"
        if basic["mean_sharpe"] > as_strategy["mean_sharpe"]
        else "Avellaneda–Stoikov"
    )

    performance_html = html_table(summary)
    scenario_html = html_table(scenario)
    adverse_html = html_table(adverse_summary)
    raw_html = html_table(raw)

    charts = [
        performance_chart,
        scenario_chart,
        risk_chart,
        sharpe_chart,
        markout_chart,
        spread_chart,
    ]

    chart_html = "\n".join(
        fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if index == 0 else False,
        )
        for index, fig in enumerate(charts)
    )

    html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>MarketMaker Quantitative Research Report</title>

<style>
body {{
    margin: 0;
    padding: 35px;
    background: #10141d;
    color: #e5e7eb;
    font-family: Arial, sans-serif;
}}

.container {{
    max-width: 1250px;
    margin: auto;
}}

h1 {{
    color: #ffffff;
    font-size: 32px;
}}

h2 {{
    color: #60a5fa;
    margin-top: 45px;
}}

p {{
    line-height: 1.7;
    color: #cbd5e1;
}}

.card {{
    background: #1b2432;
    padding: 22px;
    margin: 20px 0;
    border-radius: 10px;
}}

.data-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 20px 0;
    font-size: 13px;
}}

.data-table th {{
    background: #263449;
    color: #93c5fd;
    padding: 12px;
    text-align: left;
}}

.data-table td {{
    padding: 11px;
    border-bottom: 1px solid #334155;
}}

.data-table tr:hover {{
    background: #263449;
}}

.note {{
    color: #fbbf24;
    background: #29251b;
    padding: 15px;
    border-radius: 8px;
}}

footer {{
    margin-top: 60px;
    color: #94a3b8;
    border-top: 1px solid #334155;
    padding-top: 20px;
}}
</style>
</head>

<body>
<div class="container">

<h1>MarketMaker — Quantitative Research Report</h1>

<p>
Comparative evaluation of an inventory-aware Basic Market Maker
and an approximate Avellaneda–Stoikov implementation.
</p>

<div class="card">
<h2>Executive Summary</h2>
<p>
Primary benchmark based on mean Sharpe ratio:
<strong>{winner}</strong>.
</p>
<p>
Basic mean P&L: {basic["mean_pnl"]:,.2f}
</p>
<p>
AS mean P&L: {as_strategy["mean_pnl"]:,.2f}
</p>
<p>
Basic mean Sharpe: {basic["mean_sharpe"]:.4f}
</p>
<p>
AS mean Sharpe: {as_strategy["mean_sharpe"]:.4f}
</p>
</div>

<h2>1. Overall Performance</h2>
{performance_html}

<h2>2. Scenario-Level Performance</h2>
{scenario_html}

<h2>3. Adverse Selection Analysis</h2>
<div class="note">
The adverse-selection experiment uses the normal scenario and seed 42.
It is a separate experiment from the final five-seed validation.
Markouts are calculated only for fills with complete future horizons.
</div>

{adverse_html}

<h2>4. Individual Validation Runs</h2>
{raw_html}

<h2>5. Charts and Diagnostics</h2>
{chart_html}

<h2>6. Research Conclusions</h2>

<div class="card">
<p>
<strong>Basic Market Maker:</strong>
Higher mean P&L and mean Sharpe in the final paired validation.
It is the current primary benchmark.
</p>

<p>
<strong>Avellaneda–Stoikov:</strong>
Lower worst observed loss and worst drawdown in the final validation,
and stronger mean P&L in the trending scenario.
It remains an important alternative model.
</p>

<p>
<strong>Adverse selection:</strong>
Markout results should be interpreted separately from total strategy P&L.
Positive markout indicates favorable post-fill price movement;
negative markout indicates adverse post-fill movement.
</p>
</div>

<h2>7. Limitations</h2>
<ul>
<li>Only five validation seeds per scenario.</li>
<li>Market conditions are synthetic, not historical order-book data.</li>
<li>Results do not establish live-market profitability.</li>
<li>Transaction costs and latency are not fully represented.</li>
<li>Trending-market P&L may include directional inventory exposure.</li>
<li>The AS implementation is an approximation of the theoretical model.</li>
<li>Adverse-selection observations use a separate seed and scenario.</li>
</ul>

<footer>
MarketMaker Research Project | Phase 9.7 |
Generated from local backtesting reports.
</footer>

</div>
</body>
</html>
"""

    OUTPUT.write_text(html, encoding="utf-8")

    print("\nRESEARCH REPORT GENERATED")
    print(f"Output: {OUTPUT}")
    print(f"Validation observations: {len(raw)}")
    print(f"Adverse-selection observations: {len(adverse)}")


if __name__ == "__main__":
    create_report()
