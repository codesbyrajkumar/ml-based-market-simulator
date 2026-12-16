
import pytest

from engine.order import Order, Side, OrderType, OrderStatus
from engine.order_book import OrderBook
from engine.matching_engine import MatchingEngine


def make_order(side, price, quantity=10):
    return Order(
        side=side,
        order_type=OrderType.LIMIT,
        price=price,
        quantity=quantity,
    )


def make_market_order(side, quantity):
    return Order(
        side=side,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )


def test_full_order_match():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10000, 10))
    incoming = make_order(Side.BUY, 10000, 10)

    trades = engine.submit_order(incoming)

    assert len(trades) == 1
    assert trades[0].price == 10000
    assert trades[0].quantity == 10
    assert incoming.status == OrderStatus.FILLED


def test_partial_fill():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10000, 5))
    incoming = make_order(Side.BUY, 10000, 10)

    trades = engine.submit_order(incoming)

    assert len(trades) == 1
    assert trades[0].quantity == 5
    assert incoming.remaining_quantity == 5
    assert incoming.status == OrderStatus.PARTIALLY_FILLED
    assert engine.order_book.best_bid == 10000


def test_market_order():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10000, 10))
    incoming = make_market_order(Side.BUY, 10)

    trades = engine.submit_order(incoming)

    assert len(trades) == 1
    assert incoming.status == OrderStatus.FILLED
    assert engine.order_book.best_ask is None


def test_market_order_unfilled_remainder_cancelled():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10000, 4))
    incoming = make_market_order(Side.BUY, 10)

    trades = engine.submit_order(incoming)

    assert trades[0].quantity == 4
    assert incoming.filled_quantity == 4
    assert incoming.status == OrderStatus.CANCELLED
    assert engine.order_book.best_ask is None


def test_price_priority():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10100, 10))
    engine.submit_order(make_order(Side.SELL, 10000, 10))

    incoming = make_order(Side.BUY, 10100, 10)
    trades = engine.submit_order(incoming)

    assert len(trades) == 1
    assert trades[0].price == 10000


def test_fifo_priority():
    engine = MatchingEngine()

    first = make_order(Side.SELL, 10000, 5)
    second = make_order(Side.SELL, 10000, 5)

    engine.submit_order(first)
    engine.submit_order(second)

    incoming = make_order(Side.BUY, 10000, 5)
    engine.submit_order(incoming)

    assert first.status == OrderStatus.FILLED
    assert second.status == OrderStatus.OPEN


def test_trade_notional():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10000, 5))
    trades = engine.submit_order(make_order(Side.BUY, 10000, 5))

    assert trades[0].notional == 50000


def test_non_crossing_limit_order_rests():
    engine = MatchingEngine()

    engine.submit_order(make_order(Side.SELL, 10100, 10))
    incoming = make_order(Side.BUY, 10000, 5)

    trades = engine.submit_order(incoming)

    assert trades == []
    assert incoming.status == OrderStatus.OPEN
    assert engine.order_book.best_bid == 10000


def test_duplicate_submission_rejected():
    engine = MatchingEngine()
    order = make_order(Side.BUY, 10000, 5)

    engine.submit_order(order)

    with pytest.raises(ValueError):
        engine.submit_order(order)
