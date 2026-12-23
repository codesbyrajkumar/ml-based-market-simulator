
from engine.order import Order, OrderType
from engine.matching_engine import MatchingEngine

from market_simulator.event import (
    MarketEvent,
    MarketEventType,
)


class MarketEventGenerator:
    """Generate a chronological event log from a fresh market."""

    def __init__(self, market):
        self.market = market

    def generate(self, steps: int = 1000) -> list[MarketEvent]:
        if steps <= 0:
            raise ValueError("steps must be positive")

        if self.market.tick != 0 or self.market.events:
            raise ValueError(
                "Event generation requires a fresh MarketSimulator."
            )

        self.market.run(steps=steps)

        return list(self.market.events)


class MarketEventReplay:
    """Replay external market events against an independent exchange."""

    def __init__(self, engine: MatchingEngine):
        self.engine = engine
        self.mid_price: int | None = None
        self.processed_events = 0

        # Original external order ID -> replay exchange order ID.
        self.order_id_map: dict[str, str] = {}

    def replay_event(self, event: MarketEvent) -> list:
        if event.event_type == MarketEventType.PRICE_UPDATE:
            self.mid_price = event.price
            trades = []

        elif event.event_type == MarketEventType.NEW_ORDER:
            if (
                event.side is None
                or event.quantity is None
                or event.order_id is None
            ):
                raise ValueError("Invalid new-order event")

            order_type = (
                OrderType.MARKET
                if event.price is None
                else OrderType.LIMIT
            )

            order = Order(
                side=event.side,
                order_type=order_type,
                price=event.price,
                quantity=event.quantity,
            )

            trades = self.engine.submit_order(order)

            self.order_id_map[event.order_id] = order.order_id

        elif event.event_type == MarketEventType.CANCEL_ORDER:
            if event.order_id is None:
                raise ValueError("Missing cancellation order ID")

            replay_order_id = self.order_id_map.get(event.order_id)

            if replay_order_id is None:
                raise ValueError(
                    f"Unknown external order ID: {event.order_id}"
                )

            # The order may already have been filled by a strategy.
            if self.engine.order_book.get_order(replay_order_id) is not None:
                self.engine.order_book.cancel_order(replay_order_id)

            trades = []

        else:
            raise ValueError(
                f"Unsupported event type: {event.event_type}"
            )

        self.processed_events += 1

        return trades

    def replay(self, events: list[MarketEvent]) -> list:
        all_trades = []

        for event in events:
            trades = self.replay_event(event)
            all_trades.extend(trades)

        return all_trades
