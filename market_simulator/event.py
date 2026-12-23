
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from engine.order import Side


class MarketEventType(str, Enum):
    PRICE_UPDATE = "PRICE_UPDATE"
    NEW_ORDER = "NEW_ORDER"
    CANCEL_ORDER = "CANCEL_ORDER"


@dataclass(frozen=True)
class MarketEvent:
    """A reproducible external market event."""

    event_id: int
    event_type: MarketEventType
    timestamp: int

    price: Optional[int] = None
    side: Optional[Side] = None
    quantity: Optional[int] = None
    order_id: Optional[str] = None

    def __post_init__(self):
        if self.event_id < 0:
            raise ValueError("event_id cannot be negative")

        if self.timestamp < 0:
            raise ValueError("timestamp cannot be negative")

        if self.event_type == MarketEventType.PRICE_UPDATE:
            if self.price is None or self.price <= 0:
                raise ValueError("Price update requires positive price")

        elif self.event_type == MarketEventType.NEW_ORDER:
            if self.side is None:
                raise ValueError("New order requires a side")

            if self.quantity is None or self.quantity <= 0:
                raise ValueError("New order requires positive quantity")

            if self.price is not None and self.price <= 0:
                raise ValueError("Order price must be positive")

            if not self.order_id:
                raise ValueError("New order requires original order_id")

        elif self.event_type == MarketEventType.CANCEL_ORDER:
            if not self.order_id:
                raise ValueError("Cancellation requires order_id")

        else:
            raise ValueError(
                f"Unsupported event type: {self.event_type}"
            )
