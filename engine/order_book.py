
from typing import Optional

from engine.order import Order, Side, OrderType, OrderStatus
from engine.price_level import PriceLevel


class OrderBook:
    """
    Limit Order Book supporting:
    - BUY and SELL orders
    - Price-time priority
    - FIFO at each price level
    - Order lookup
    - Order cancellation
    - Partial fills
    - Market depth
    """

    def __init__(self):
        self.bids: dict[int, PriceLevel] = {}
        self.asks: dict[int, PriceLevel] = {}

    # --------------------------------------------------
    # ORDER COLLECTION
    # --------------------------------------------------

    @property
    def orders(self) -> dict[str, Order]:
        """Return all active orders indexed by order ID."""

        active_orders = {}

        for side in (self.bids, self.asks):
            for level in side.values():
                for order in level.orders:
                    active_orders[order.order_id] = order

        return active_orders

    def get_order(self, order_id: str) -> Optional[Order]:
        """Find an active order by ID."""

        return self.orders.get(order_id)

    def _get_side(self, side: Side) -> dict[int, PriceLevel]:
        return self.bids if side == Side.BUY else self.asks

    # --------------------------------------------------
    # BEST PRICES
    # --------------------------------------------------

    @property
    def best_bid(self) -> Optional[int]:
        if not self.bids:
            return None

        return max(self.bids)

    @property
    def best_ask(self) -> Optional[int]:
        if not self.asks:
            return None

        return min(self.asks)

    @property
    def spread(self) -> Optional[int]:
        if self.best_bid is None or self.best_ask is None:
            return None

        return self.best_ask - self.best_bid

    @property
    def mid_price(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None

        return (self.best_bid + self.best_ask) / 2

    # --------------------------------------------------
    # ADD ORDERS
    # --------------------------------------------------

    def add_order(self, order: Order) -> None:
        """Add a limit order to the book."""

        if order.order_type != OrderType.LIMIT:
            raise ValueError("Only limit orders can be added.")

        if order.status not in (
            OrderStatus.PENDING,
            OrderStatus.PARTIALLY_FILLED,
        ):
            raise ValueError("Invalid order status.")

        if order.price is None or order.price <= 0:
            raise ValueError("Invalid order price.")

        if order.order_id in self.orders:
            raise ValueError("Order already exists in the book.")

        side = self._get_side(order.side)
        price = order.price

        if price not in side:
            side[price] = PriceLevel(price)

        side[price].add_order(order)

        if order.status == OrderStatus.PENDING:
            order.status = OrderStatus.OPEN

    # --------------------------------------------------
    # CANCEL ORDERS
    # --------------------------------------------------

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an active order and remove it from the book."""

        order = self.get_order(order_id)

        if order is None:
            return False

        side = self._get_side(order.side)
        price = order.price

        if price not in side:
            return False

        order.cancel()

        level = side[price]
        level.remove_order(order_id)

        if not level.orders:
            del side[price]

        return True

    # --------------------------------------------------
    # REMOVE FILLED ORDERS
    # --------------------------------------------------

    def remove_filled_order(self, order: Order) -> None:
        """Remove a fully executed order."""

        side = self._get_side(order.side)
        price = order.price

        if price not in side:
            return

        level = side[price]
        level.remove_order(order.order_id)

        if not level.orders:
            del side[price]

    # --------------------------------------------------
    # MARKET DEPTH
    # --------------------------------------------------

    def market_depth(self, levels: int = 5) -> dict:
        """Return aggregated market depth."""

        if levels <= 0:
            raise ValueError("levels must be positive.")

        bids = [
            {
                "price": price,
                "quantity": level.total_quantity,
            }
            for price, level in sorted(
                self.bids.items(),
                reverse=True,
            )[:levels]
        ]

        asks = [
            {
                "price": price,
                "quantity": level.total_quantity,
            }
            for price, level in sorted(
                self.asks.items(),
            )[:levels]
        ]

        return {
            "bids": bids,
            "asks": asks,
        }
