
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True, slots=True)
class Trade:
    trade_id: str
    buyer_order_id: str
    seller_order_id: str
    price: int
    quantity: int
    timestamp: datetime

    @property
    def notional(self) -> int:
        return self.price * self.quantity
