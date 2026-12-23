
from dataclasses import dataclass
from math import log
from typing import Optional


@dataclass(frozen=True)
class ASQuote:
    """Bid and ask quotes produced by the AS strategy."""

    reservation_price: float
    bid_price: Optional[int]
    ask_price: Optional[int]
    total_spread: float
    half_spread: float


class AvellanedaStoikovQuoter:
    """
    Practical Avellaneda-Stoikov quoting model.

    Price inputs and volatility must use consistent price units.
    Volatility is expressed per square root of the chosen time unit.
    k is the inverse-price sensitivity of order arrival intensity.
    """

    def __init__(
        self,
        gamma: float = 0.000001,
        k: float = 1.5,
        max_position: int = 100,
        quote_quantity: int = 10,
    ):
        if gamma <= 0:
            raise ValueError("gamma must be positive")

        if k <= 0:
            raise ValueError("k must be positive")

        if max_position <= 0:
            raise ValueError("max_position must be positive")

        if quote_quantity <= 0:
            raise ValueError("quote_quantity must be positive")

        self.gamma = gamma
        self.k = k
        self.max_position = max_position
        self.quote_quantity = quote_quantity

    def reservation_price(
        self,
        mid_price: float,
        inventory: int,
        volatility: float,
        time_remaining: float,
    ) -> float:
        if mid_price <= 0:
            raise ValueError("mid_price must be positive")

        if volatility < 0:
            raise ValueError("volatility cannot be negative")

        if time_remaining < 0:
            raise ValueError("time_remaining cannot be negative")

        inventory_adjustment = (
            inventory
            * self.gamma
            * volatility**2
            * time_remaining
        )

        return mid_price - inventory_adjustment

    def calculate_spread(
        self,
        volatility: float,
        time_remaining: float,
    ) -> float:
        if volatility < 0:
            raise ValueError("volatility cannot be negative")

        if time_remaining < 0:
            raise ValueError("time_remaining cannot be negative")

        inventory_risk = (
            self.gamma
            * volatility**2
            * time_remaining
        )

        order_arrival_component = (
            2 / self.gamma
        ) * log(1 + self.gamma / self.k)

        return inventory_risk + order_arrival_component

    def generate_quotes(
        self,
        mid_price: float,
        inventory: int,
        volatility: float,
        time_remaining: float,
        best_bid: Optional[int] = None,
        best_ask: Optional[int] = None,
    ) -> ASQuote:

        if abs(inventory) > self.max_position:
            raise ValueError("inventory exceeds max_position")

        reservation = self.reservation_price(
            mid_price,
            inventory,
            volatility,
            time_remaining,
        )

        total_spread = self.calculate_spread(
            volatility,
            time_remaining,
        )

        half_spread = total_spread / 2

        raw_bid = reservation - half_spread
        raw_ask = reservation + half_spread

        bid = int(raw_bid)
        ask = int(raw_ask) + 1

        # Do not cross the current opposite best quote.
        if best_ask is not None:
            bid = min(bid, best_ask - 1)

        if best_bid is not None:
            ask = max(ask, best_bid + 1)

        # Suppress quotes that would exceed inventory limits.
        if inventory + self.quote_quantity > self.max_position:
            bid = None

        if inventory - self.quote_quantity < -self.max_position:
            ask = None

        return ASQuote(
            reservation_price=reservation,
            bid_price=bid,
            ask_price=ask,
            total_spread=total_spread,
            half_spread=half_spread,
        )
