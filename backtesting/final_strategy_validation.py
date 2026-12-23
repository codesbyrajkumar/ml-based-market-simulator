
import csv
from pathlib import Path
from statistics import mean

from market_simulator.market import MarketSimulator
from market_simulator.event_replay import MarketEventGenerator
from backtesting.same_event_backtester import run_same_event_backtest


STRATEGIES = {
    "basic": {
        "max_position": 100,
        "half_spread": 5,
        "inventory_skew": 0.5,
        "quote_quantity": 10,
    },
    "avellaneda_stoikov": {
        "max_position": 100,
        "gamma": 0.000001,
        "k": 1.5,
        "quote_quantity": 10,
    },
}

SCENARIOS = ["normal", "trending", "high_volatility"]
SEEDS = [789, 2026, 3141, 2718, 9999]


def generate_events(scenario, seed, steps=1000):
    market = MarketSimulator(
        scenario=scenario,
        seed=seed,
    )

    generator = MarketEventGenerator(market)

    return generator.generate(steps=steps)


def run_validation():
    raw_results = []

    total_runs = len(SCENARIOS) * len(SEEDS) * len(STRATEGIES)
    run_number = 0

    for scenario in SCENARIOS:
        for seed in SEEDS:
            print(f"\nGenerating events: {scenario}, seed={seed}")

            events = generate_events(scenario, seed)

            for strategy_name, config in STRATEGIES.items():
                run_number += 1
                print(
                    f"[{run_number}/{total_runs}] "
                    f"Running {strategy_name} | {scenario} | seed={seed}"
                )

                result = run_same_event_backtest(
                    strategy_name=strategy_name,
                    scenario=scenario,
                    steps=1000,
                    seed=seed,
                    events=events,
                    **config,
                )

                if result["event_count"] != result["processed_events"]:
                    raise RuntimeError(
                        f"Event mismatch: {strategy_name}, "
                        f"{scenario}, seed={seed}"
                    )

                metrics = result["metrics"]

                raw_results.append({
                    "strategy": strategy_name,
                    "scenario": scenario,
                    "seed": seed,
                    "total_pnl": metrics.total_pnl,
                    "total_return": metrics.total_return,
                    "sharpe_ratio": metrics.sharpe_ratio,
                    "max_drawdown": metrics.max_drawdown,
                    "max_drawdown_pct": metrics.max_drawdown_pct,
                    "fill_rate": metrics.fill_rate,
                    "max_inventory": result["max_inventory"],
                    "average_abs_inventory": result["average_abs_inventory"],
                    "event_count": result["event_count"],
                    "processed_events": result["processed_events"],
                })

    return raw_results


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"No results to save: {path}")

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_results(raw_results):
    summaries = []

    for strategy in STRATEGIES:
        rows = [
            row for row in raw_results
            if row["strategy"] == strategy
        ]

        summaries.append({
            "strategy": strategy,
            "mean_pnl": mean(r["total_pnl"] for r in rows),
            "median_pnl": sorted(r["total_pnl"] for r in rows)[len(rows) // 2],
            "worst_pnl": min(r["total_pnl"] for r in rows),
            "mean_sharpe": mean(
                r["sharpe_ratio"] for r in rows
                if r["sharpe_ratio"] is not None
            ),
            "mean_drawdown": mean(r["max_drawdown"] for r in rows),
            "worst_drawdown": max(r["max_drawdown"] for r in rows),
            "mean_fill_rate": mean(r["fill_rate"] for r in rows),
            "mean_max_inventory": mean(
                r["max_inventory"] for r in rows
            ),
            "pnl_std": (
                sum(
                    (r["total_pnl"] - mean(x["total_pnl"] for x in rows)) ** 2
                    for r in rows
                ) / len(rows)
            ) ** 0.5,
        })

    return summaries


def summarize_by_scenario(raw_results):
    summaries = []

    for strategy in STRATEGIES:
        for scenario in SCENARIOS:
            rows = [
                r for r in raw_results
                if r["strategy"] == strategy
                and r["scenario"] == scenario
            ]

            summaries.append({
                "strategy": strategy,
                "scenario": scenario,
                "mean_pnl": mean(r["total_pnl"] for r in rows),
                "mean_sharpe": mean(
                    r["sharpe_ratio"] for r in rows
                    if r["sharpe_ratio"] is not None
                ),
                "mean_drawdown": mean(
                    r["max_drawdown"] for r in rows
                ),
                "worst_pnl": min(r["total_pnl"] for r in rows),
            })

    return summaries


def main():
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)

    raw_results = run_validation()

    summary = summarize_results(raw_results)
    scenario_summary = summarize_by_scenario(raw_results)

    save_csv(
        reports_dir / "final_strategy_validation_raw.csv",
        raw_results,
    )

    save_csv(
        reports_dir / "final_strategy_validation_summary.csv",
        summary,
    )

    save_csv(
        reports_dir / "final_strategy_validation_by_scenario.csv",
        scenario_summary,
    )

    print("\nFINAL VALIDATION COMPLETED")
    print(f"Total backtests: {len(raw_results)}")
    print("Reports saved in reports/")


if __name__ == "__main__":
    main()
