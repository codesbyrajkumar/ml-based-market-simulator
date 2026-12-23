
from pathlib import Path

import pandas as pd

from backtesting.same_event_backtester import run_same_event_backtest
from market_simulator.market import MarketSimulator
from market_simulator.event_replay import MarketEventGenerator


SCENARIOS = ["normal", "trending", "high_volatility"]

# These seeds were not used in the original parameter sweep.
VALIDATION_SEEDS = [789, 2026, 3141, 2718, 9999]

CONFIGURATIONS = [
    {
        "name": "optimized_1",
        "half_spread": 10,
        "inventory_skew": 1.0,
        "max_position": 50,
    },
    {
        "name": "optimized_2",
        "half_spread": 10,
        "inventory_skew": 0.5,
        "max_position": 50,
    },
    {
        "name": "optimized_3",
        "half_spread": 8,
        "inventory_skew": 1.0,
        "max_position": 50,
    },
    {
        "name": "original_baseline",
        "half_spread": 5,
        "inventory_skew": 0.5,
        "max_position": 100,
    },
]


def generate_events(scenario, seed, steps):
    market = MarketSimulator(
        scenario=scenario,
        seed=seed,
    )

    generator = MarketEventGenerator(market)
    return generator.generate(steps)


def main():
    steps = 1000
    initial_capital = 1_000_000

    raw_results = []

    total_runs = (
        len(SCENARIOS)
        * len(VALIDATION_SEEDS)
        * len(CONFIGURATIONS)
    )

    completed = 0

    print("=" * 75)
    print("BASIC MARKET MAKER — OUT-OF-SAMPLE VALIDATION")
    print("=" * 75)
    print(f"Total backtests: {total_runs}")

    for scenario in SCENARIOS:
        for seed in VALIDATION_SEEDS:

            events = generate_events(
                scenario=scenario,
                seed=seed,
                steps=steps,
            )

            for config in CONFIGURATIONS:

                result = run_same_event_backtest(
                    strategy_name="basic",
                    scenario=scenario,
                    steps=steps,
                    seed=seed,
                    initial_capital=initial_capital,
                    max_position=config["max_position"],
                    quote_quantity=10,
                    half_spread=config["half_spread"],
                    inventory_skew=config["inventory_skew"],
                    events=events,
                )

                if result["event_count"] != result["processed_events"]:
                    raise RuntimeError(
                        f"Event mismatch: {scenario}, seed={seed}, "
                        f"config={config['name']}"
                    )

                metrics = result["metrics"]

                raw_results.append({
                    "configuration": config["name"],
                    "scenario": scenario,
                    "seed": seed,
                    "half_spread": config["half_spread"],
                    "inventory_skew": config["inventory_skew"],
                    "max_position": config["max_position"],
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
                    "max_inventory": result["max_inventory"],
                    "average_abs_inventory": (
                        result["average_abs_inventory"]
                    ),
                })

                completed += 1

                if completed % 10 == 0:
                    print(f"Completed {completed}/{total_runs}")

    raw = pd.DataFrame(raw_results)

    summary = (
        raw.groupby("configuration", as_index=False)
        .agg(
            mean_pnl=("total_pnl", "mean"),
            median_pnl=("total_pnl", "median"),
            worst_pnl=("total_pnl", "min"),
            mean_return=("total_return", "mean"),
            mean_sharpe=("sharpe_ratio", "mean"),
            mean_drawdown=("max_drawdown", "mean"),
            worst_drawdown=("max_drawdown", "max"),
            mean_fill_rate=("fill_rate", "mean"),
            mean_max_inventory=("max_inventory", "mean"),
            pnl_std=("total_pnl", "std"),
        )
    )

    summary = summary.sort_values(
        "mean_sharpe",
        ascending=False,
    ).reset_index(drop=True)

    reports = Path("reports")
    reports.mkdir(exist_ok=True)

    raw.to_csv(
        reports / "basic_validation_raw.csv",
        index=False,
    )

    summary.to_csv(
        reports / "basic_validation_summary.csv",
        index=False,
    )

    scenario_summary = (
        raw.groupby(
            ["configuration", "scenario"],
            as_index=False,
        )
        .agg(
            mean_pnl=("total_pnl", "mean"),
            mean_sharpe=("sharpe_ratio", "mean"),
            mean_drawdown=("max_drawdown", "mean"),
            worst_pnl=("total_pnl", "min"),
        )
    )

    scenario_summary.to_csv(
        reports / "basic_validation_by_scenario.csv",
        index=False,
    )

    print("\nOVERALL VALIDATION RESULTS")
    print("=" * 110)
    print(summary.to_string(index=False))

    print("\nSCENARIO RESULTS")
    print("=" * 110)
    print(scenario_summary.to_string(index=False))

    print("\nSaved:")
    print("reports/basic_validation_raw.csv")
    print("reports/basic_validation_summary.csv")
    print("reports/basic_validation_by_scenario.csv")

    print("\nOUT-OF-SAMPLE VALIDATION COMPLETED")


if __name__ == "__main__":
    main()
