from __future__ import annotations

from typing import Any

from market_maker.basic_market_maker import BasicMarketMaker
from market_maker.avellaneda_stoikov_market_maker import (
    AvellanedaStoikovMarketMaker,
)
from market_simulator.market import MarketSimulator
from market_simulator.scenarios import SCENARIOS
from backtesting.metrics import calculate_metrics


def run_backtest(
    strategy_name: str = "basic",
    scenario: str = "normal",
    steps: int = 1000,
    seed: int = 42,
    initial_price: int = 10000,
    initial_capital: float = 1_000_000,
    max_position: int = 100,
    quote_quantity: int = 10,
    half_spread: int = 5,
    inventory_skew: float = 0.5,
    gamma: float = 0.000001,
    k: float = 1.5,
) -> dict[str, Any]:
    """
    Run a market-making strategy against the simulated exchange.

    Prices are represented in integer ticks. Scenario volatility
    is annualized fractional volatility.
    """

    if strategy_name not in {"basic", "avellaneda_stoikov"}:
        raise ValueError(
            "strategy_name must be 'basic' or 'avellaneda_stoikov'"
        )

    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    if steps <= 0:
        raise ValueError("steps must be positive")

    if initial_price <= 0:
        raise ValueError("initial_price must be positive")

    if initial_capital <= 0:
        raise ValueError("initial_capital must be positive")

    # Create the market simulator.
    market = MarketSimulator(
        initial_price=initial_price,
        scenario=scenario,
        seed=seed,
    )

    # Both strategies use the simulator's matching engine.
    if strategy_name == "basic":
        strategy = BasicMarketMaker(
            engine=market.engine,
            max_position=max_position,
            half_spread=half_spread,
            inventory_skew=inventory_skew,
            quote_quantity=quote_quantity,
        )
    else:
        strategy = AvellanedaStoikovMarketMaker(
            engine=market.engine,
            max_position=max_position,
            gamma=gamma,
            k=k,
            quote_quantity=quote_quantity,
        )

    scenario_volatility = SCENARIOS[scenario]["volatility"]

    equity_curve = [initial_capital]
    records = []

    all_own_order_ids: set[str] = set()
    submitted_quantity = 0
    executed_quantity = 0

    max_abs_inventory = 0
    inventory_sum = 0

    processed_market_trades = 0

    for step_number in range(1, steps + 1):

        # Run one market event. The first call also seeds liquidity.
        market_result = market.run(steps=1)[0]

        mid_price = market_result["mid_price"]

        # Identify fills involving any order submitted by our strategy.
        new_trades = market.engine.trades[processed_market_trades:]

        for trade in new_trades:
            is_our_trade = (
                trade.buyer_order_id in all_own_order_ids
                or trade.seller_order_id in all_own_order_ids
            )

            if is_our_trade:
                executed_quantity += trade.quantity

        processed_market_trades = len(market.engine.trades)

        # Reconcile executions before calculating new quotes.
        strategy.reconcile_trades()

        # Generate the next set of quotes.
        if strategy_name == "basic":
            submitted_orders = strategy.update_quotes(mid_price)

        else:
            # Convert annualized fractional volatility into
            # annualized absolute volatility measured in price ticks.
            volatility_ticks = mid_price * scenario_volatility

            # Remaining time is expressed in years.
            time_remaining = (steps - step_number + 1) / 252

            submitted_orders = strategy.update_quotes(
                mid_price=mid_price,
                volatility=volatility_ticks,
                time_remaining=time_remaining,
            )

        # Track only orders submitted by our strategy.
        for order in submitted_orders:
            all_own_order_ids.add(order.order_id)
            submitted_quantity += order.quantity

        # Reconcile again in case any quote executed immediately.
        snapshot = strategy.snapshot(mid_price)

        equity = initial_capital + snapshot["mark_to_market"]
        equity_curve.append(equity)

        position = snapshot["position"]

        max_abs_inventory = max(
            max_abs_inventory,
            abs(position),
        )

        inventory_sum += abs(position)

        records.append({
            "step": step_number,
            "mid_price": mid_price,
            "position": position,
            "cash": snapshot["cash"],
            "pnl": snapshot["mark_to_market"],
            "equity": equity,
            "best_bid": market_result["best_bid"],
            "best_ask": market_result["best_ask"],
            "quote_count": snapshot["quote_count"],
        })

    # Calculate portfolio performance.
    metrics = calculate_metrics(
        equity_curve=equity_curve,
        initial_capital=initial_capital,
        submitted_quantity=submitted_quantity,
        executed_quantity=executed_quantity,
        periods_per_year=252,
    )

    return {
        "strategy": strategy_name,
        "scenario": scenario,
        "seed": seed,
        "steps": steps,
        "metrics": metrics.to_dict(),
        "equity_curve": equity_curve,
        "records": records,
        "submitted_quantity": submitted_quantity,
        "executed_quantity": executed_quantity,
        "max_abs_inventory": max_abs_inventory,
        "average_abs_inventory": inventory_sum / steps,
        "final_position": strategy.inventory.position,
        "final_cash": strategy.inventory.cash,
    }