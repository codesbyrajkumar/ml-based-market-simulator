from __future__ import annotations

from backtesting.backtester import run_backtest


STRATEGIES = [
    "basic",
    "avellaneda_stoikov",
]

SCENARIOS = [
    "normal",
    "trending",
    "high_volatility",
]


def compare_strategies(
    steps: int = 1000,
    seed: int = 42,
    initial_capital: float = 1_000_000,
) -> list[dict]:
    """
    Compare market-making strategies across multiple scenarios.
    """

    results = []

    for scenario in SCENARIOS:
        for strategy in STRATEGIES:

            result = run_backtest(
                strategy_name=strategy,
                scenario=scenario,
                steps=steps,
                seed=seed,
                initial_capital=initial_capital,
            )

            metrics = result["metrics"]

            results.append({
                "strategy": strategy,
                "scenario": scenario,
                "total_pnl": metrics["total_pnl"],
                "total_return": metrics["total_return"],
                "sharpe_ratio": metrics["sharpe_ratio"],
                "max_drawdown": metrics["max_drawdown"],
                "max_drawdown_pct": metrics["max_drawdown_pct"],
                "fill_rate": metrics["fill_rate"],
                "submitted_quantity": result["submitted_quantity"],
                "executed_quantity": result["executed_quantity"],
                "max_abs_inventory": result["max_abs_inventory"],
                "average_abs_inventory": result["average_abs_inventory"],
                "final_position": result["final_position"],
            })

    return results


def print_comparison(results: list[dict]) -> None:
    """Print a readable strategy comparison table."""

    headers = [
        "Strategy",
        "Scenario",
        "P&L",
        "Return",
        "Sharpe",
        "Max DD",
        "Fill Rate",
        "Max Inv.",
    ]

    print("\nSTRATEGY PERFORMANCE COMPARISON")
    print("=" * 112)

    print(
        f"{headers[0]:<22}"
        f"{headers[1]:<18}"
        f"{headers[2]:>12}"
        f"{headers[3]:>12}"
        f"{headers[4]:>10}"
        f"{headers[5]:>12}"
        f"{headers[6]:>12}"
        f"{headers[7]:>12}"
    )

    print("-" * 112)

    for result in results:

        sharpe = result["sharpe_ratio"]

        sharpe_text = (
            f"{sharpe:.3f}"
            if sharpe is not None
            else "N/A"
        )

        print(
            f"{result['strategy']:<22}"
            f"{result['scenario']:<18}"
            f"{result['total_pnl']:>12.2f}"
            f"{result['total_return']:>10.2f}%"
            f"{sharpe_text:>10}"
            f"{result['max_drawdown']:>12.2f}"
            f"{result['fill_rate']:>11.2%}"
            f"{result['max_abs_inventory']:>12}"
        )

    print("=" * 112)


if __name__ == "__main__":

    comparison_results = compare_strategies(
        steps=1000,
        seed=42,
    )

    print_comparison(comparison_results)