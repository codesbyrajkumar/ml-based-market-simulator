
from dataclasses import dataclass, field
from enum import Enum
from uuid import uuid4


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass(slots=True)
class Order:
    side: Side
    order_type: OrderType
    quantity: int
    price: int | None = None
    order_id: str = field(default_factory=lambda: str(uuid4()))
    filled_quantity: int = 0
    status: OrderStatus = OrderStatus.PENDING

    def __post_init__(self):
        if self.quantity <= 0:
            raise ValueError("Order quantity must be positive.")

        if self.order_type == OrderType.LIMIT:
            if self.price is None or self.price <= 0:
                raise ValueError(
                    "Limit orders require a positive price."
                )

        if self.order_type == OrderType.MARKET:
            if self.price is not None:
                raise ValueError(
                    "Market orders must not specify a limit price."
                )

    @property
    def remaining_quantity(self) -> int:
        return self.quantity - self.filled_quantity

    def fill(self, quantity: int) -> None:
        if quantity <= 0:
            raise ValueError("Fill quantity must be positive.")

        if quantity > self.remaining_quantity:
            raise ValueError("Fill exceeds remaining quantity.")

        self.filled_quantity += quantity

        if self.remaining_quantity == 0:
            self.status = OrderStatus.FILLED
        else:
            self.status = OrderStatus.PARTIALLY_FILLED

    def cancel(self) -> None:
        if self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        ):
            raise ValueError("This order cannot be cancelled.")

        self.status = OrderStatus.CANCELLED

    def __repr__(self) -> str:
        return (
            f"Order(id={self.order_id[:8]}, "
            f"side={self.side.value}, "
            f"type={self.order_type.value}, "
            f"price={self.price}, "
            f"quantity={self.quantity}, "
            f"remaining={self.remaining_quantity}, "
            f"status={self.status.value})"
        )
