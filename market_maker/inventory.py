
class Inventory:
    """Tracks the market maker's position and cash."""

    def __init__(self, max_position: int = 100):
        if max_position <= 0:
            raise ValueError("Maximum position must be positive.")

        self.position = 0
        self.cash = 0
        self.max_position = max_position

    def can_buy(self, quantity: int) -> bool:
        return quantity > 0 and (
            self.position + quantity <= self.max_position
        )

    def can_sell(self, quantity: int) -> bool:
        return quantity > 0 and (
            self.position - quantity >= -self.max_position
        )

    def execute_buy(self, price: int, quantity: int) -> None:
        if price <= 0 or quantity <= 0:
            raise ValueError("Price and quantity must be positive.")

        if not self.can_buy(quantity):
            raise ValueError("Maximum long position exceeded.")

        self.position += quantity
        self.cash -= price * quantity

    def execute_sell(self, price: int, quantity: int) -> None:
        if price <= 0 or quantity <= 0:
            raise ValueError("Price and quantity must be positive.")

        if not self.can_sell(quantity):
            raise ValueError("Maximum short position exceeded.")

        self.position -= quantity
        self.cash += price * quantity

    def mark_to_market(self, mid_price: int) -> int:
        if mid_price <= 0:
            raise ValueError("Mid-price must be positive.")

        return self.cash + self.position * mid_price
