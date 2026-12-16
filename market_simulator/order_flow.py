
import numpy as np

from engine.order import Order, Side, OrderType


class OrderFlowGenerator:
    def __init__(
        self,
        market_order_probability: float = 0.30,
        seed: int | None = 42,
    ):
        if not 0 <= market_order_probability <= 1:
            raise ValueError("Probability must be between 0 and 1.")

        self.market_order_probability = market_order_probability
        self.rng = np.random.default_rng(seed)

    def generate_order(self, mid_price: int) -> Order:
        if mid_price <= 0:
            raise ValueError("Mid-price must be positive.")

        side = (
            Side.BUY
            if self.rng.random() < 0.5
            else Side.SELL
        )

        quantity = int(self.rng.integers(1, 21))

        if self.rng.random() < self.market_order_probability:
            return Order(
                side=side,
                order_type=OrderType.MARKET,
                quantity=quantity,
            )

        offset = int(self.rng.integers(1, 6))

        if side == Side.BUY:
            price = mid_price - offset
        else:
            price = mid_price + offset

        return Order(
            side=side,
            order_type=OrderType.LIMIT,
            price=max(1, price),
            quantity=quantity,
        )
