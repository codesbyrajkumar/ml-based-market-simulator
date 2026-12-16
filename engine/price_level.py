
from collections import deque

from engine.order import Order


class PriceLevel:
    """FIFO queue of orders at one price."""

    def __init__(self, price: int):
        if price <= 0:
            raise ValueError("Price must be positive.")

        self.price = price
        self.orders: deque[Order] = deque()

    @property
    def total_quantity(self) -> int:
        return sum(order.remaining_quantity for order in self.orders)

    def add_order(self, order: Order) -> None:
        if order.price != self.price:
            raise ValueError("Order price does not match price level.")

        self.orders.append(order)

    def remove_order(self, order_id: str) -> bool:
        for order in self.orders:
            if order.order_id == order_id:
                self.orders.remove(order)
                return True

        return False

    def __len__(self) -> int:
        return len(self.orders)
