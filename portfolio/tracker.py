class PortfolioTracker:
    """
    Average-cost portfolio accounting for simulated trades.
    Prices and P&L are expressed in ticks.
    """

    def __init__(self, initial_cash=1_000_000):
        self.initial_cash = initial_cash
        self.cash = initial_cash

        self.position = 0
        self.average_entry_price = 0.0
        self.realized_pnl = 0.0

        self.trade_count = 0
        self.total_volume = 0

        self.order_ids = set()
        self.processed_trade_ids = set()

    def register_order(self, order_id):
        self.order_ids.add(order_id)

    def _apply_fill(self, signed_quantity, price):
        old_position = self.position
        new_position = old_position + signed_quantity

        self.cash -= signed_quantity * price

        # Opening or increasing a position
        if old_position == 0 or (
            old_position * signed_quantity > 0
        ):
            old_cost = (
                abs(old_position) * self.average_entry_price
            )

            new_cost = abs(signed_quantity) * price

            self.average_entry_price = (
                (old_cost + new_cost) / abs(new_position)
            )

        else:
            # Closing an existing position
            closed_quantity = min(
                abs(old_position),
                abs(signed_quantity),
            )

            direction = 1 if old_position > 0 else -1

            self.realized_pnl += (
                closed_quantity
                * (price - self.average_entry_price)
                * direction
            )

            if new_position == 0:
                self.average_entry_price = 0.0

            elif old_position * new_position < 0:
                # Position reversed
                self.average_entry_price = float(price)

        self.position = new_position

    def process_trade(self, trade):
        if trade.trade_id in self.processed_trade_ids:
            return False

        is_buyer = trade.buyer_order_id in self.order_ids
        is_seller = trade.seller_order_id in self.order_ids

        if not is_buyer and not is_seller:
            return False

        if is_buyer:
            self._apply_fill(
                trade.quantity,
                trade.price,
            )

        if is_seller:
            self._apply_fill(
                -trade.quantity,
                trade.price,
            )

        self.processed_trade_ids.add(trade.trade_id)
        self.trade_count += 1
        self.total_volume += trade.quantity

        return True

    def snapshot(self, mark_price):
        unrealized_pnl = (
            self.position
            * (mark_price - self.average_entry_price)
        )

        equity = self.cash + self.position * mark_price

        return {
            "initial_cash": self.initial_cash,
            "cash": self.cash,
            "position": self.position,
            "average_entry_price": self.average_entry_price,
            "mark_price": mark_price,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "total_pnl": equity - self.initial_cash,
            "equity": equity,
            "trade_count": self.trade_count,
            "total_volume": self.total_volume,
        }