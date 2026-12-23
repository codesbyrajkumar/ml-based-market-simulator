
from market_simulator.market import MarketSimulator
from market_simulator.event_replay import MarketEventGenerator

from backtesting.same_event_backtester import (
    run_same_event_backtest,
)


def compare_same_events(
    scenario: str = "normal",
    steps: int = 1000,
    seed: int = 42,
    initial_capital: float = 1_000_000,
):
    """
    Compare strategies using exactly the same external
    market event stream.
    """

    # Generate one shared event stream.
    source_market = MarketSimulator(
        scenario=scenario,
        seed=seed,
    )

    generator = MarketEventGenerator(source_market)
    events = generator.generate(steps)

    results = {}

    # Run both strategies against the same events.
    for strategy_name in (
        "basic",
        "avellaneda_stoikov",
    ):
        results[strategy_name] = run_same_event_backtest(
            strategy_name=strategy_name,
            scenario=scenario,
            steps=steps,
            seed=seed,
            initial_capital=initial_capital,
            events=events,
        )

    return results


def print_same_event_comparison(results):
    """Print and verify the strategy comparison."""

    print("\nSAME-EVENT STRATEGY COMPARISON")
    print("=" * 105)

    print(
        f"{'Strategy':<24}"
        f"{'P&L':>12}"
        f"{'Return':>12}"
        f"{'Sharpe':>12}"
        f"{'Max DD':>12}"
        f"{'Fill Rate':>12}"
        f"{'Max Inv.':>12}"
    )

    print("-" * 105)

    for strategy_name, result in results.items():
        metrics = result["metrics"]

        print(
            f"{strategy_name:<24}"
            f"{metrics.total_pnl:>12,.2f}"
            f"{metrics.total_return:>11.2f}%"
            f"{metrics.sharpe_ratio:>12.3f}"
            f"{metrics.max_drawdown:>12,.2f}"
            f"{metrics.fill_rate:>11.2%}"
            f"{result['max_inventory']:>12}"
        )

    print("-" * 105)

    # Verify both strategies received the same event count.
    event_counts = {
        result["event_count"]
        for result in results.values()
    }

    processed_counts = {
        result["processed_events"]
        for result in results.values()
    }

    assert len(event_counts) == 1, (
        "Strategies received different event counts."
    )

    assert len(processed_counts) == 1, (
        "Strategies processed different event counts."
    )

    print(f"Events per strategy: {next(iter(event_counts))}")
    print(f"Processed events: {next(iter(processed_counts))}")
    print("SAME-EVENT COMPARISON VERIFIED")

if __name__ == "__main__":
    results = compare_same_events(
        scenario="normal",
        steps=1000,
        seed=42,
    )

    print_same_event_comparison(results)