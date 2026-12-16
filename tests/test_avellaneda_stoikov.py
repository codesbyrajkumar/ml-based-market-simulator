
import pytest

from market_maker.avellaneda_stoikov import (
    AvellanedaStoikovQuoter,
)


@pytest.fixture
def quoter():
    return AvellanedaStoikovQuoter(
        gamma=0.1,
        k=1.5,
        max_position=20,
        quote_quantity=5,
    )


def test_reservation_price_without_inventory(quoter):
    price = quoter.reservation_price(
        mid_price=10000,
        inventory=0,
        volatility=10,
        time_remaining=1,
    )

    assert price == 10000


def test_positive_inventory_lowers_reservation_price(quoter):
    price = quoter.reservation_price(
        mid_price=10000,
        inventory=10,
        volatility=10,
        time_remaining=1,
    )

    assert price < 10000


def test_negative_inventory_raises_reservation_price(quoter):
    price = quoter.reservation_price(
        mid_price=10000,
        inventory=-10,
        volatility=10,
        time_remaining=1,
    )

    assert price > 10000


def test_spread_increases_with_volatility(quoter):
    low = quoter.calculate_spread(
        volatility=5,
        time_remaining=1,
    )

    high = quoter.calculate_spread(
        volatility=20,
        time_remaining=1,
    )

    assert high > low


def test_spread_increases_with_time_remaining(quoter):
    short = quoter.calculate_spread(
        volatility=10,
        time_remaining=0.5,
    )

    long = quoter.calculate_spread(
        volatility=10,
        time_remaining=2,
    )

    assert long > short


def test_quotes_are_around_reservation_price(quoter):
    quote = quoter.generate_quotes(
        mid_price=10000,
        inventory=0,
        volatility=10,
        time_remaining=1,
    )

    assert quote.bid_price < quote.ask_price
    assert quote.reservation_price == 10000


def test_bid_suppressed_at_max_inventory(quoter):
    quote = quoter.generate_quotes(
        mid_price=10000,
        inventory=20,
        volatility=10,
        time_remaining=1,
    )

    assert quote.bid_price is None
    assert quote.ask_price is not None


def test_ask_suppressed_at_min_inventory(quoter):
    quote = quoter.generate_quotes(
        mid_price=10000,
        inventory=-20,
        volatility=10,
        time_remaining=1,
    )

    assert quote.ask_price is None
    assert quote.bid_price is not None


def test_quotes_do_not_cross_external_book(quoter):
    quote = quoter.generate_quotes(
        mid_price=10000,
        inventory=0,
        volatility=10,
        time_remaining=1,
        best_bid=9999,
        best_ask=10001,
    )

    assert quote.bid_price < 10001
    assert quote.ask_price > 9999


def test_invalid_gamma_rejected():
    with pytest.raises(ValueError):
        AvellanedaStoikovQuoter(gamma=0)


def test_invalid_volatility_rejected(quoter):
    with pytest.raises(ValueError):
        quoter.calculate_spread(
            volatility=-1,
            time_remaining=1,
        )


def test_inventory_beyond_limit_rejected(quoter):
    with pytest.raises(ValueError):
        quoter.generate_quotes(
            mid_price=10000,
            inventory=21,
            volatility=10,
            time_remaining=1,
        )
