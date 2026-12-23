
from engine.matching_engine import MatchingEngine
from market_maker.adaptive_market_maker import AdaptiveMarketMaker


def test_normal_regime_parameters():
    maker = AdaptiveMarketMaker(MatchingEngine())

    maker.update_quotes(
        10000,
        {"regime": "NORMAL"},
    )

    assert maker.current_regime == "NORMAL"
    assert maker.quoter.half_spread == 5
    assert maker.quoter.quote_quantity == 10


def test_high_volatility_parameters():
    maker = AdaptiveMarketMaker(MatchingEngine())

    maker.update_quotes(
        10000,
        {"regime": "HIGH_VOLATILITY"},
    )

    assert maker.quoter.half_spread == 12
    assert maker.quoter.quote_quantity == 3
    assert maker.inventory.max_position == 40


def test_illiquid_parameters():
    maker = AdaptiveMarketMaker(MatchingEngine())

    maker.update_quotes(
        10000,
        {"regime": "ILLIQUID"},
    )

    assert maker.quoter.half_spread == 15
    assert maker.quoter.quote_quantity == 2


def test_unknown_regime_uses_warmup():
    maker = AdaptiveMarketMaker(MatchingEngine())

    maker.update_quotes(
        10000,
        {"regime": "UNKNOWN"},
    )

    assert maker.current_regime == "WARMUP"
    assert maker.quoter.half_spread == 7


def test_snapshot_contains_regime():
    maker = AdaptiveMarketMaker(MatchingEngine())

    maker.update_quotes(
        10000,
        {"regime": "TRENDING"},
    )

    result = maker.snapshot(10000)

    assert result["strategy"] == "ADAPTIVE"
    assert result["regime"] == "TRENDING"
