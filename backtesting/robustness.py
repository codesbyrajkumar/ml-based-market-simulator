
import csv
from pathlib import Path
from statistics import mean

from market_simulator.market import MarketSimulator
from market_simulator.event_replay import MarketEventGenerator
from market_simulator.scenarios import SCENARIOS

from backtesting.same_event_backtester import (
    run_same_event_backtest,
)


DEFAULT_SEEDS = [42, 123, 456, 789, 2026]

STRATEGIES = [
    "basic",
    "avellaneda_stoikov",
]


def run_robustness_tests(
    scenarios=None,
    seeds=None,
    steps=1000,
    initial_capital=1_000_000,
    save_csv=True,
):
    """
    Run multiple strategies across market scenarios and seeds.

    Both strategies receive exactly the same external event
    stream for each scenario and seed.
    """

    if scenarios is None:
        scenarios = list(SCENARIOS.keys())

    if seeds is None:
        seeds = DEFAULT_SEEDS.copy()

    if not scenarios:
        raise ValueError("At least one scenario is required.")

    if not seeds:
        raise ValueError("At least one seed is required.")

    if steps <= 0:
        raise ValueError("steps must be positive.")

    for scenario in scenarios:
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")

    runs = []

    total_combinations = (
        len(scenarios) * len(seeds) * len(STRATEGIES)
    )

    completed = 0

    print("\nSTARTING ROBUSTNESS TESTING")
    print("=" * 65)
    print(f"Scenarios: {scenarios}")
    print(f"Seeds: {seeds}")
    print(f"Steps per backtest: {steps}")
    print(f"Total backtests: {total_combinations}")
    print("=" * 65)

    # -----------------------------------------------------
    # Generate one event stream per scenario and seed.
    # Reuse that exact stream for both strategies.
    # -----------------------------------------------------

    for scenario in scenarios:
        for seed in seeds:

            source_market = MarketSimulator(
                scenario=scenario,
                seed=seed,
            )

            generator = MarketEventGenerator(source_market)
            events = generator.generate(steps)

            pair_results = {}

            for strategy_name in STRATEGIES:

                result = run_same_event_backtest(
                    strategy_name=strategy_name,
                    scenario=scenario,
                    steps=steps,
                    seed=seed,
                    initial_capital=initial_capital,
                    events=events,
                )

                metrics = result["metrics"]

                run_record = {
                    "scenario": scenario,
                    "seed": seed,
                    "strategy": strategy_name,
                    "event_count": result["event_count"],
                    "processed_events": result["processed_events"],
                    "total_pnl": metrics.total_pnl,
                    "total_return": metrics.total_return,
                    "sharpe_ratio": metrics.sharpe_ratio,
                    "max_drawdown": metrics.max_drawdown,
                    "max_drawdown_pct": metrics.max_drawdown_pct,
                    "fill_rate": metrics.fill_rate,
                    "max_inventory": result["max_inventory"],
                    "average_abs_inventory": (
                        result["average_abs_inventory"]
                    ),
                    "final_position": result["final_position"],
                }

                runs.append(run_record)
                pair_results[strategy_name] = result

                completed += 1

                print(
                    f"[{completed}/{total_combinations}] "
                    f"{scenario:<16} "
                    f"seed={seed:<5} "
                    f"{strategy_name:<22} "
                    f"P&L={metrics.total_pnl:>10,.2f}"
                )

            # Verify identical event streams were processed.
            first = pair_results["basic"]
            second = pair_results["avellaneda_stoikov"]

            assert first["event_count"] == second["event_count"], (
                "Event count mismatch between strategies."
            )

            assert (
                first["processed_events"]
                == second["processed_events"]
            ), "Processed event count mismatch."

    # -----------------------------------------------------
    # Build aggregate summaries.
    # -----------------------------------------------------

    def summarize(records):
        return {
            "runs": len(records),
            "average_pnl": mean(
                row["total_pnl"] for row in records
            ),
            "average_return": mean(
                row["total_return"] for row in records
            ),
            "average_sharpe": mean(
                row["sharpe_ratio"] for row in records
            ),
            "worst_drawdown": max(
                row["max_drawdown"] for row in records
            ),
            "average_drawdown": mean(
                row["max_drawdown"] for row in records
            ),
            "average_fill_rate": mean(
                row["fill_rate"] for row in records
            ),
            "maximum_inventory": max(
                row["max_inventory"] for row in records
            ),
            "average_abs_inventory": mean(
                row["average_abs_inventory"] for row in records
            ),
        }

    summary = {}

    for strategy_name in STRATEGIES:
        strategy_records = [
            row for row in runs
            if row["strategy"] == strategy_name
        ]

        summary[strategy_name] = summarize(strategy_records)

    # -----------------------------------------------------
    # Scenario-specific summaries.
    # -----------------------------------------------------

    scenario_summary = {}

    for scenario in scenarios:
        scenario_summary[scenario] = {}

        for strategy_name in STRATEGIES:
            scenario_records = [
                row for row in runs
                if (
                    row["scenario"] == scenario
                    and row["strategy"] == strategy_name
                )
            ]

            scenario_summary[scenario][strategy_name] = (
                summarize(scenario_records)
            )

    # -----------------------------------------------------
    # Save detailed CSV report.
    # -----------------------------------------------------

    csv_path = None

    if save_csv:
        reports_dir = Path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)

        csv_path = reports_dir / "robustness_results.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(runs[0].keys()),
            )

            writer.writeheader()
            writer.writerows(runs)

    return {
        "runs": runs,
        "summary": summary,
        "scenario_summary": scenario_summary,
        "csv_path": str(csv_path) if csv_path else None,
    }


def print_robustness_report(results):
    """Print overall and scenario-specific performance."""

    print("\n\nOVERALL ROBUSTNESS RESULTS")
    print("=" * 120)

    print(
        f"{'Strategy':<24}"
        f"{'Runs':>7}"
        f"{'Avg P&L':>14}"
        f"{'Avg Return':>13}"
        f"{'Avg Sharpe':>13}"
        f"{'Worst DD':>14}"
        f"{'Avg Fill':>12}"
        f"{'Max Inv.':>11}"
    )

    print("-" * 120)

    for strategy_name, stats in results["summary"].items():
        print(
            f"{strategy_name:<24}"
            f"{stats['runs']:>7}"
            f"{stats['average_pnl']:>14,.2f}"
            f"{stats['average_return']:>12.2f}%"
            f"{stats['average_sharpe']:>13.3f}"
            f"{stats['worst_drawdown']:>14,.2f}"
            f"{stats['average_fill_rate']:>11.2%}"
            f"{stats['maximum_inventory']:>11}"
        )

    print("=" * 120)

    print("\nSCENARIO-SPECIFIC RESULTS")
    print("=" * 120)

    for scenario, strategies in results["scenario_summary"].items():

        print(f"\nScenario: {scenario}")
        print("-" * 100)

        print(
            f"{'Strategy':<24}"
            f"{'Avg P&L':>14}"
            f"{'Avg Sharpe':>14}"
            f"{'Worst DD':>14}"
            f"{'Avg Fill':>12}"
            f"{'Max Inv.':>12}"
        )

        for strategy_name, stats in strategies.items():
            print(
                f"{strategy_name:<24}"
                f"{stats['average_pnl']:>14,.2f}"
                f"{stats['average_sharpe']:>14.3f}"
                f"{stats['worst_drawdown']:>14,.2f}"
                f"{stats['average_fill_rate']:>11.2%}"
                f"{stats['maximum_inventory']:>12}"
            )

    print("\n" + "=" * 120)
    print("ROBUSTNESS TESTING COMPLETED")

    if results["csv_path"]:
        print(f"Detailed CSV report: {results['csv_path']}")
