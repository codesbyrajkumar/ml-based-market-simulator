
from itertools import product
from typing import Any

import pandas as pd

from backtesting.same_event_backtester import run_same_event_backtest
from market_simulator.market import MarketSimulator
from market_simulator.event_replay import MarketEventGenerator


HALF_SPREADS = [3, 5, 8, 10]
INVENTORY_SKEWS = [0.25, 0.5, 1.0]
MAX_POSITIONS = [50, 75, 100]

SCENARIOS = ["normal", "trending", "high_volatility"]
SEEDS = [42, 123, 456]


def generate_shared_events(
    scenario: str,
    seed: int,
    steps: int,
):
    market = MarketSimulator(
        scenario=scenario,
        seed=seed,
    )

    generator = MarketEventGenerator(market)
    return generator.generate(steps)


def run_basic_parameter_sweep(
    steps: int = 1000,
    initial_capital: float = 1_000_000,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
) -> pd.DataFrame:

    scenarios = scenarios or SCENARIOS
    seeds = seeds or SEEDS

    results: list[dict[str, Any]] = []

    configurations = list(
        product(
            HALF_SPREADS,
            INVENTORY_SKEWS,
            MAX_POSITIONS,
        )
    )

    total_runs = (
        len(scenarios)
        * len(seeds)
        * len(configurations)
    )

    completed = 0

    print(f"Configurations: {len(configurations)}")
    print(f"Total backtests: {total_runs}")

    for scenario in scenarios:
        for seed in seeds:

            print(
                f"\nGenerating events: "
                f"{scenario}, seed={seed}"
            )

            events = generate_shared_events(
                scenario=scenario,
                seed=seed,
                steps=steps,
            )

            for (
                half_spread,
                inventory_skew,
                max_position,
            ) in configurations:

                result = run_same_event_backtest(
                    strategy_name="basic",
                    scenario=scenario,
                    steps=steps,
                    seed=seed,
                    initial_capital=initial_capital,
                    max_position=max_position,
                    quote_quantity=10,
                    half_spread=half_spread,
                    inventory_skew=inventory_skew,
                    events=events,
                )

                metrics = result["metrics"]

                results.append(
                    {
                        "scenario": scenario,
                        "seed": seed,
                        "half_spread": half_spread,
                        "inventory_skew": inventory_skew,
                        "max_position": max_position,
                        "total_pnl": metrics.total_pnl,
                        "total_return": metrics.total_return,
                        "sharpe_ratio": (
                            metrics.sharpe_ratio
                            if metrics.sharpe_ratio is not None
                            else 0.0
                        ),
                        "max_drawdown": metrics.max_drawdown,
                        "max_drawdown_pct": metrics.max_drawdown_pct,
                        "fill_rate": metrics.fill_rate,
                        "executed_quantity": (
                            metrics.total_executed_quantity
                        ),
                        "max_inventory": result["max_inventory"],
                        "average_abs_inventory": (
                            result["average_abs_inventory"]
                        ),
                        "final_position": result["final_position"],
                        "event_count": result["event_count"],
                        "processed_events": result["processed_events"],
                    }
                )

                completed += 1

                if completed % 20 == 0:
                    print(
                        f"Completed {completed}/{total_runs}"
                    )

    dataframe = pd.DataFrame(results)

    return dataframe


def rank_parameter_sweep(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:

    if dataframe.empty:
        raise ValueError("No parameter sweep results to rank.")

    # Aggregate performance across scenarios and seeds.
    summary = (
        dataframe
        .groupby(
            [
                "half_spread",
                "inventory_skew",
                "max_position",
            ],
            as_index=False,
        )
        .agg(
            mean_pnl=("total_pnl", "mean"),
            median_pnl=("total_pnl", "median"),
            mean_return=("total_return", "mean"),
            mean_sharpe=("sharpe_ratio", "mean"),
            mean_drawdown=("max_drawdown", "mean"),
            worst_drawdown=("max_drawdown", "max"),
            mean_fill_rate=("fill_rate", "mean"),
            mean_max_inventory=("max_inventory", "mean"),
            worst_pnl=("total_pnl", "min"),
            pnl_std=("total_pnl", "std"),
        )
    )

    summary["pnl_std"] = summary["pnl_std"].fillna(0.0)

    # Transparent score: reward Sharpe and returns,
    # penalize drawdown and inconsistent P&L.
    summary["robust_score"] = (
        summary["mean_sharpe"]
        - 0.00001 * summary["mean_drawdown"]
        - 0.000005 * summary["pnl_std"]
    )

    summary = summary.sort_values(
        by="robust_score",
        ascending=False,
    ).reset_index(drop=True)

    summary.insert(
        0,
        "rank",
        range(1, len(summary) + 1),
    )

    return summary
