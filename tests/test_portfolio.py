from engine.trade import Trade
from datetime import datetime, timezone

from portfolio.tracker import PortfolioTracker


def make_trade(trade_id, buyer, seller, price, quantity):
    return Trade(
        trade_id=trade_id,
        buyer_order_id=buyer,
        seller_order_id=seller,
        price=price,
        quantity=quantity,
        timestamp=datetime.now(timezone.utc),
    )


def test_long_position():
    portfolio = PortfolioTracker()
    portfolio.register_order("buy1")

    portfolio.process_trade(
        make_trade("t1", "buy1", "external", 100, 10)
    )

    result = portfolio.snapshot(110)

    assert result["position"] == 10
    assert result["average_entry_price"] == 100
    assert result["unrealized_pnl"] == 100
    assert result["total_pnl"] == 100


def test_realized_pnl():
    portfolio = PortfolioTracker()
    portfolio.register_order("buy1")
    portfolio.register_order("sell1")

    portfolio.process_trade(
        make_trade("t1", "buy1", "external", 100, 10)
    )

    portfolio.process_trade(
        make_trade("t2", "external", "sell1", 120, 10)
    )

    result = portfolio.snapshot(120)

    assert result["position"] == 0
    assert result["realized_pnl"] == 200
    assert result["total_pnl"] == 200


def test_short_position():
    portfolio = PortfolioTracker()
    portfolio.register_order("sell1")

    portfolio.process_trade(
        make_trade("t1", "external", "sell1", 100, 5)
    )

    result = portfolio.snapshot(90)

    assert result["position"] == -5
    assert result["unrealized_pnl"] == 50


def test_duplicate_trade():
    portfolio = PortfolioTracker()
    portfolio.register_order("buy1")

    trade = make_trade(
        "t1", "buy1", "external", 100, 10
    )

    portfolio.process_trade(trade)
    portfolio.process_trade(trade)

    assert portfolio.position == 10
    assert portfolio.trade_count == 1


def test_position_reversal():
    portfolio = PortfolioTracker()
    portfolio.register_order("buy1")
    portfolio.register_order("sell1")

    portfolio.process_trade(
        make_trade("t1", "buy1", "external", 100, 10)
    )

    portfolio.process_trade(
        make_trade("t2", "external", "sell1", 120, 15)
    )

    result = portfolio.snapshot(110)

    assert result["position"] == -5
    assert result["realized_pnl"] == 200
    assert result["average_entry_price"] == 120
    assert result["unrealized_pnl"] == 50
    assert result["total_pnl"] == 250


def test_external_trade_ignored():
    portfolio = PortfolioTracker()

    portfolio.process_trade(
        make_trade("t1", "external1", "external2", 100, 10)
    )

    assert portfolio.position == 0
    assert portfolio.trade_count == 0