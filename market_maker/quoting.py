
from dataclasses import dataclass


@dataclass(frozen=True)
class Quote:
    bid_price: int | None
    ask_price: int | None
    quantity: int


class InventoryAwareQuoter:
    def __init__(
        self,
        half_spread: int = 5,
        inventory_skew: float = 0.5,
        quote_quantity: int = 10,
    ):
        if half_spread < 1:
            raise ValueError("Half spread must be at least one tick.")

        if inventory_skew < 0:
            raise ValueError("Inventory skew cannot be negative.")

        if quote_quantity <= 0:
            raise ValueError("Quote quantity must be positive.")

        self.half_spread = half_spread
        self.inventory_skew = inventory_skew
        self.quote_quantity = quote_quantity

    def calculate_quote(
        self,
        mid_price: int,
        inventory: int,
        max_position: int,
        best_bid: int | None = None,
        best_ask: int | None = None,
    ) -> Quote:
        if mid_price <= 0:
            raise ValueError("Mid-price must be positive.")

        if max_position <= 0:
            raise ValueError("Maximum position must be positive.")

        if abs(inventory) > max_position:
            raise ValueError("Inventory exceeds position limit.")

        reservation_price = (
            mid_price - inventory * self.inventory_skew
        )

        bid = int(reservation_price - self.half_spread)
        ask = int(reservation_price + self.half_spread)

        # Never cross the current opposite best price.
        if best_ask is not None:
            bid = min(bid, best_ask - 1)

        if best_bid is not None:
            ask = max(ask, best_bid + 1)

        # Respect inventory limits.
        bid_price = (
            max(1, bid)
            if inventory + self.quote_quantity <= max_position
            else None
        )

        ask_price = (
            max(1, ask)
            if inventory - self.quote_quantity >= -max_position
            else None
        )

        return Quote(
            bid_price=bid_price,
            ask_price=ask_price,
            quantity=self.quote_quantity,
        )
