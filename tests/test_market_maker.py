
import pytest

from engine.order import Order, Side, OrderType
from engine.matching_engine import MatchingEngine

from market_maker.inventory import Inventory
from market_maker.quoting import InventoryAwareQuoter
from market_maker.basic_market_maker import BasicMarketMaker


def test_inventory_buy():
    inventory = Inventory(max_position=100)

    inventory.execute_buy(10000, 10)

    assert inventory.position == 10
    assert inventory.cash == -100000


def test_inventory_sell():
    inventory = Inventory(max_position=100)

    inventory.execute_sell(10000, 10)

    assert inventory.position == -10
    assert inventory.cash == 100000


def test_inventory_limit():
    inventory = Inventory(max_position=10)

    assert inventory.can_buy(10)
    assert not inventory.can_buy(11)


def test_inventory_rejects_excess_position():
    inventory = Inventory(max_position=10)

    with pytest.raises(ValueError):
        inventory.execute_buy(10000, 11)


def test_mark_to_market():
    inventory = Inventory()

    inventory.execute_buy(10000, 10)

    assert inventory.mark_to_market(10200) == 2000


def test_quoter_calculates_prices():
    quoter = InventoryAwareQuoter(
        half_spread=5,
        inventory_skew=0,
        quote_quantity=10,
    )

    quote = quoter.calculate_quote(
        mid_price=10000,
        inventory=0,
        max_position=100,
    )

    assert quote.bid_price == 9995
    assert quote.ask_price == 10005


def test_inventory_skews_quotes_downward():
    quoter = InventoryAwareQuoter(
        half_spread=5,
        inventory_skew=1,
        quote_quantity=10,
    )

    quote = quoter.calculate_quote(
        mid_price=10000,
        inventory=10,
        max_position=100,
    )

    assert quote.bid_price == 9985
    assert quote.ask_price == 9995


def test_market_maker_places_two_quotes():
    engine = MatchingEngine()
    maker = BasicMarketMaker(engine)

    orders = maker.update_quotes(10000)

    assert len(orders) == 2
    assert len(maker.quote_order_ids) == 2


def test_market_maker_tracks_sell_execution():
    engine = MatchingEngine()
    maker = BasicMarketMaker(engine)

    maker.update_quotes(10000)

    market_buy = Order(
        side=Side.BUY,
        order_type=OrderType.MARKET,
        quantity=5,
    )

    engine.submit_order(market_buy)
    maker.reconcile_trades()

    assert maker.inventory.position == -5
    assert maker.inventory.cash == 50025


def test_market_maker_tracks_buy_execution():
    engine = MatchingEngine()
    maker = BasicMarketMaker(engine)

    maker.update_quotes(10000)

    market_sell = Order(
        side=Side.SELL,
        order_type=OrderType.MARKET,
        quantity=5,
    )

    engine.submit_order(market_sell)
    maker.reconcile_trades()

    assert maker.inventory.position == 5
    assert maker.inventory.cash == -49975


def test_market_maker_respects_inventory_limit():
    engine = MatchingEngine()

    maker = BasicMarketMaker(
        engine,
        max_position=10,
        quote_quantity=10,
    )

    maker.inventory.position = 10

    orders = maker.update_quotes(10000)

    assert len(orders) == 1
    assert orders[0].side == Side.SELL


def test_market_maker_snapshot():
    engine = MatchingEngine()
    maker = BasicMarketMaker(engine)

    maker.update_quotes(10000)

    snapshot = maker.snapshot(10000)

    assert snapshot["position"] == 0
    assert snapshot["mid_price"] == 10000
    assert snapshot["quote_count"] == 2
