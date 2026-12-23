
from collections import defaultdict
from typing import Any

from engine.matching_engine import MatchingEngine

from market_maker.basic_market_maker import BasicMarketMaker
from market_maker.avellaneda_stoikov_market_maker import (
    AvellanedaStoikovMarketMaker,
)

from market_simulator.market import MarketSimulator
from market_simulator.event import MarketEvent
from market_simulator.event_replay import (
    MarketEventGenerator,
    MarketEventReplay,
)
from market_simulator.scenarios import SCENARIOS

from backtesting.metrics import calculate_metrics


def run_same_event_backtest(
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
    events: list[MarketEvent] | None = None,
) -> dict[str, Any]:

    # 1. Validate inputs
    if strategy_name not in ("basic", "avellaneda_stoikov"):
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

    if max_position <= 0 or quote_quantity <= 0:
        raise ValueError("Position and quote quantity must be positive")

    # 2. Generate or reuse events
    if events is None:
        source_market = MarketSimulator(
            initial_price=initial_price,
            scenario=scenario,
            seed=seed,
        )

        generator = MarketEventGenerator(source_market)
        events = generator.generate(steps)

    if not events:
        raise ValueError("Event stream cannot be empty")

    events_by_timestamp = defaultdict(list)

    for event in events:
        if event.timestamp < 0 or event.timestamp > steps:
            raise ValueError(
                f"Event timestamp {event.timestamp} is outside the backtest range."
            )
        events_by_timestamp[event.timestamp].append(event)

    # 3. Create exchange and replay engine
    engine = MatchingEngine()
    replay = MarketEventReplay(engine)

    # 4. Initialize strategy
    if strategy_name == "basic":
        strategy = BasicMarketMaker(
            engine=engine,
            max_position=max_position,
            half_spread=half_spread,
            inventory_skew=inventory_skew,
            quote_quantity=quote_quantity,
        )
    else:
        strategy = AvellanedaStoikovMarketMaker(
            engine=engine,
            max_position=max_position,
            gamma=gamma,
            k=k,
            quote_quantity=quote_quantity,
        )

    # 5. Tracking variables
    equity_curve = []
    records = []
    strategy_fills = []

    submitted_quantity = 0
    executed_quantity = 0

    max_abs_inventory = 0
    inventory_sum = 0
    inventory_observations = 0

    processed_trade_index = 0
    strategy_order_ids: set[str] = set()

    mid_price = initial_price
    scenario_volatility = SCENARIOS[scenario]["volatility"]

    # 6. Collect strategy order IDs
    def collect_strategy_order_ids():
        quote_ids = getattr(strategy, "quote_order_ids", set())
        strategy_order_ids.update(quote_ids)

    # 7. Capture new strategy trades
    def account_for_new_trades(timestamp: int):
        nonlocal processed_trade_index
        nonlocal executed_quantity

        collect_strategy_order_ids()

        new_trades = engine.trades[processed_trade_index:]

        for trade in new_trades:
            buyer_is_strategy = (
                trade.buyer_order_id in strategy_order_ids
            )
            seller_is_strategy = (
                trade.seller_order_id in strategy_order_ids
            )

            if not buyer_is_strategy and not seller_is_strategy:
                continue

            if buyer_is_strategy and seller_is_strategy:
                raise RuntimeError(
                    "Both sides of a trade belong to the strategy."
                )

            executed_quantity += trade.quantity

            if buyer_is_strategy:
                side = "BUY"
                strategy_order_id = trade.buyer_order_id
            else:
                side = "SELL"
                strategy_order_id = trade.seller_order_id

            strategy_fills.append(
                {
                    "trade_id": trade.trade_id,
                    "timestamp": timestamp,
                    "side": side,
                    "price": trade.price,
                    "quantity": trade.quantity,
                    "notional": trade.notional,
                    "strategy_order_id": strategy_order_id,
                    "mid_price_at_fill": mid_price,
                }
            )

        processed_trade_index = len(engine.trades)

    # 8. Update strategy quotes
    def update_strategy_quotes(timestamp: int):
        nonlocal submitted_quantity

        collect_strategy_order_ids()

        strategy.reconcile_trades()

        if strategy_name == "basic":
            new_orders = strategy.update_quotes(mid_price)
        else:
            volatility_ticks = mid_price * scenario_volatility

            time_remaining = max(
                (steps - timestamp + 1) / 252,
                0.0,
            )

            new_orders = strategy.update_quotes(
                mid_price=mid_price,
                volatility=volatility_ticks,
                time_remaining=time_remaining,
            )

        if new_orders:
            for order in new_orders:
                strategy_order_ids.add(order.order_id)

        collect_strategy_order_ids()

        strategy.reconcile_trades()
        account_for_new_trades(timestamp)

        if new_orders:
            for order in new_orders:
                submitted_quantity += order.quantity

    # 9. Main event replay loop
    for timestamp in range(steps + 1):

        timestamp_events = events_by_timestamp.get(timestamp, [])

        # Replay events one at a time to maintain fill-price alignment.
        for event in timestamp_events:
            replay.replay_event(event)

            if replay.mid_price is not None:
                mid_price = replay.mid_price

            account_for_new_trades(timestamp)

        # Initial timestamp establishes external liquidity.
        if timestamp > 0:
            update_strategy_quotes(timestamp)
        else:
            strategy.reconcile_trades()
            account_for_new_trades(timestamp)

        # 10. Record portfolio state
        snapshot = strategy.snapshot(mid_price)

        position = snapshot["position"]
        cash = snapshot["cash"]
        mark_to_market = snapshot["mark_to_market"]

        equity = initial_capital + mark_to_market
        equity_curve.append(equity)

        abs_inventory = abs(position)

        max_abs_inventory = max(
            max_abs_inventory,
            abs_inventory,
        )

        inventory_sum += abs_inventory
        inventory_observations += 1

        records.append(
            {
                "timestamp": timestamp,
                "mid_price": mid_price,
                "position": position,
                "cash": cash,
                "equity": equity,
                "mark_to_market": mark_to_market,
                "best_bid": engine.order_book.best_bid,
                "best_ask": engine.order_book.best_ask,
                "spread": engine.order_book.spread,
                "quote_count": snapshot["quote_count"],
            }
        )

    # 11. Final trade accounting
    account_for_new_trades(steps)

    # 12. Performance metrics
    if not equity_curve:
        raise RuntimeError(
            "Backtest completed without recording equity."
        )

    metrics = calculate_metrics(
        equity_curve=equity_curve,
        initial_capital=initial_capital,
        submitted_quantity=submitted_quantity,
        executed_quantity=executed_quantity,
    )

    final_snapshot = strategy.snapshot(mid_price)

    average_abs_inventory = (
        inventory_sum / inventory_observations
        if inventory_observations else 0.0
    )

    # 13. Return results
    return {
        "strategy": strategy_name,
        "scenario": scenario,
        "seed": seed,
        "steps": steps,
        "event_count": len(events),
        "processed_events": replay.processed_events,
        "metrics": metrics,
        "equity_curve": equity_curve,
        "records": records,
        "strategy_fills": strategy_fills,
        "submitted_quantity": submitted_quantity,
        "executed_quantity": executed_quantity,
        "max_inventory": max_abs_inventory,
        "average_abs_inventory": average_abs_inventory,
        "final_position": final_snapshot["position"],
        "final_cash": final_snapshot["cash"],
        "final_mid_price": mid_price,
        "final_mark_to_market": final_snapshot["mark_to_market"],
    }
