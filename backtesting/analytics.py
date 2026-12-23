from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtesting.backtester import run_backtest


STRATEGIES = ["basic", "avellaneda_stoikov"]

SCENARIOS = ["normal", "trending", "high_volatility"]


def run_analytics(
    steps: int = 1000,
    seed: int = 42,
    initial_capital: float = 1_000_000,
    output_dir: str = "reports",
) -> dict:
    """Run strategy backtests and generate an analytics report."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    backtest_results = []
    metric_rows = []

    print("\nRunning six strategy backtests...\n")

    for scenario in SCENARIOS:
        for strategy_name in STRATEGIES:

            print(f"Running {strategy_name} | {scenario}")

            result = run_backtest(
                strategy_name=strategy_name,
                scenario=scenario,
                steps=steps,
                seed=seed,
                initial_capital=initial_capital,
            )

            backtest_results.append(result)

            metrics = result["metrics"]

            metric_rows.append({
                "strategy": strategy_name,
                "scenario": scenario,
                "total_pnl": metrics["total_pnl"],
                "total_return_pct": metrics["total_return"],
                "sharpe_ratio": metrics["sharpe_ratio"],
                "max_drawdown": metrics["max_drawdown"],
                "max_drawdown_pct": metrics["max_drawdown_pct"],
                "fill_rate_pct": metrics["fill_rate"] * 100,
                "submitted_quantity": result["submitted_quantity"],
                "executed_quantity": result["executed_quantity"],
                "max_abs_inventory": result["max_abs_inventory"],
                "average_abs_inventory": result["average_abs_inventory"],
            })

    metrics_df = pd.DataFrame(metric_rows)

    # Save performance metrics.
    metrics_file = output_path / "strategy_metrics.csv"
    metrics_df.to_csv(metrics_file, index=False)

    # Create the four-panel analytics report.
    fig = make_subplots(
        rows=4,
        cols=1,
        subplot_titles=(
            "Equity Curves",
            "Drawdown",
            "Inventory Exposure",
            "Per-Step P&L Distribution",
        ),
        vertical_spacing=0.09,
    )

    for result in backtest_results:

        strategy = result["strategy"]
        scenario = result["scenario"]
        label = f"{strategy} | {scenario}"

        records_df = pd.DataFrame(result["records"])

        # 1. Equity curve
        equity_values = [initial_capital] + records_df["equity"].tolist()

        fig.add_trace(
            go.Scatter(
                x=list(range(len(equity_values))),
                y=equity_values,
                mode="lines",
                name=label,
                legendgroup=label,
            ),
            row=1,
            col=1,
        )

        # 2. Drawdown
        equity_series = pd.Series(equity_values)
        running_peak = equity_series.cummax()

        drawdown = (
            running_peak - equity_series
        ) / running_peak * 100

        fig.add_trace(
            go.Scatter(
                x=list(range(len(drawdown))),
                y=drawdown,
                mode="lines",
                name=label,
                legendgroup=label,
                showlegend=False,
            ),
            row=2,
            col=1,
        )

        # 3. Inventory exposure
        fig.add_trace(
            go.Scatter(
                x=records_df["step"],
                y=records_df["position"],
                mode="lines",
                name=label,
                legendgroup=label,
                showlegend=False,
            ),
            row=3,
            col=1,
        )

        # 4. Per-step P&L distribution
        step_pnl = records_df["equity"].diff().dropna()

        fig.add_trace(
            go.Histogram(
                x=step_pnl,
                name=label,
                legendgroup=label,
                opacity=0.55,
                showlegend=False,
            ),
            row=4,
            col=1,
        )

    fig.update_layout(
        title={
            "text": "MarketMaker — Quantitative Strategy Analytics",
            "x": 0.5,
        },
        template="plotly_dark",
        height=1500,
        hovermode="x unified",
        barmode="overlay",
        legend_title="Strategy | Scenario",
    )

    fig.update_xaxes(title_text="Simulation Step", row=1, col=1)
    fig.update_yaxes(title_text="Equity (ticks × quantity)", row=1, col=1)

    fig.update_xaxes(title_text="Simulation Step", row=2, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)

    fig.update_xaxes(title_text="Simulation Step", row=3, col=1)
    fig.update_yaxes(title_text="Position (units)", row=3, col=1)

    fig.update_xaxes(title_text="Per-step P&L", row=4, col=1)
    fig.update_yaxes(title_text="Frequency", row=4, col=1)

    # Save interactive HTML report.
    html_file = output_path / "strategy_analytics.html"
    fig.write_html(str(html_file))

    print("\nAnalytics generated successfully.")
    print(f"Metrics CSV: {metrics_file}")
    print(f"Interactive report: {html_file}")

    print("\nPERFORMANCE SUMMARY")
    print(metrics_df.to_string(index=False))

    return {
        "results": backtest_results,
        "metrics": metrics_df,
        "figure": fig,
        "html_file": html_file,
        "csv_file": metrics_file,
    }


if __name__ == "__main__":
    run_analytics()