
from engine.order import Order, Side, OrderType, OrderStatus
from engine.price_level import PriceLevel


class OrderBook:
    """A price-time-priority limit order book."""

    def __init__(self):
        self.bids: dict[int, PriceLevel] = {}
        self.asks: dict[int, PriceLevel] = {}
        self.orders: dict[str, Order] = {}

    def add_order(self, order: Order) -> None:
        if order.order_type != OrderType.LIMIT:
            raise ValueError("Only limit orders can rest in the book.")

        if order.status not in (
            OrderStatus.PENDING,
            OrderStatus.PARTIALLY_FILLED,
        ):
            raise ValueError("Order cannot be added in its current state.")

        if order.remaining_quantity <= 0:
            raise ValueError("No remaining quantity to add.")

        if order.order_id in self.orders:
            raise ValueError("Duplicate order ID.")

        levels = self.bids if order.side == Side.BUY else self.asks

        if order.price not in levels:
            levels[order.price] = PriceLevel(order.price)

        levels[order.price].add_order(order)

        if order.status == OrderStatus.PENDING:
            order.status = OrderStatus.OPEN

        self.orders[order.order_id] = order

    def cancel_order(self, order_id: str) -> bool:
        order = self.orders.get(order_id)

        if order is None:
            return False

        levels = self.bids if order.side == Side.BUY else self.asks
        level = levels.get(order.price)

        if level is None or not level.remove_order(order_id):
            return False

        order.cancel()
        del self.orders[order_id]

        if len(level) == 0:
            del levels[order.price]

        return True

    def remove_filled_order(self, order: Order) -> None:
        levels = self.bids if order.side == Side.BUY else self.asks
        level = levels.get(order.price)

        if level is None or not level.remove_order(order.order_id):
            raise ValueError("Filled order not found in the book.")

        self.orders.pop(order.order_id, None)

        if len(level) == 0:
            del levels[order.price]

    @property
    def best_bid(self) -> int | None:
        return max(self.bids) if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return min(self.asks) if self.asks else None

    @property
    def spread(self) -> int | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def mid_price(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2

    def market_depth(self, levels: int = 5) -> dict:
        if levels <= 0:
            raise ValueError("Levels must be positive.")

        return {
            "bids": [
                {
                    "price": price,
                    "quantity": self.bids[price].total_quantity,
                }
                for price in sorted(self.bids, reverse=True)[:levels]
            ],
            "asks": [
                {
                    "price": price,
                    "quantity": self.asks[price].total_quantity,
                }
                for price in sorted(self.asks)[:levels]
            ],
        }
