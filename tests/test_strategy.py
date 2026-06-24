from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from almanak.framework.teardown import TeardownMode
from strategy import TASwapRSIStrategy


class _Envelope:
    def __init__(self, impact_bps: int):
        self.value = SimpleNamespace(price_impact_bps=impact_bps)


class _Market:
    def __init__(
        self,
        *,
        timestamp: datetime,
        rsi: Decimal,
        price: Decimal,
        quote_balance: Decimal,
        quote_balance_usd: Decimal,
        base_balance: Decimal,
        base_balance_usd: Decimal,
        buy_impact_bps: int = 10,
        sell_impact_bps: int = 10,
    ):
        self.timestamp = timestamp
        self.chain = "polygon"
        self._rsi = rsi
        self._price = price
        self._balances = {
            "USDC": SimpleNamespace(balance=quote_balance, balance_usd=quote_balance_usd),
            "WMATIC": SimpleNamespace(balance=base_balance, balance_usd=base_balance_usd),
        }
        self._buy_impact_bps = buy_impact_bps
        self._sell_impact_bps = sell_impact_bps

    def balance(self, token: str):
        return self._balances[token]

    def price(self, token: str):
        assert token == "WMATIC"
        return self._price

    def rsi(self, token: str, period: int = 14, timeframe: str | None = None):
        assert token == "WMATIC"
        assert period == 14
        assert timeframe == "5m"
        return SimpleNamespace(value=self._rsi)

    def estimate_slippage(self, token_in: str, token_out: str, amount: Decimal, chain: str | None = None, protocol: str | None = None):
        assert amount >= Decimal("0")
        assert chain == "polygon"
        assert protocol == "uniswap_v3"
        if token_in == "USDC" and token_out == "WMATIC":
            return _Envelope(self._buy_impact_bps)
        return _Envelope(self._sell_impact_bps)


@pytest.fixture
def config() -> dict:
    return {
        "chain": "polygon",
        "protocol": "uniswap_v3",
        "base_token": "WMATIC",
        "quote_token": "USDC",
        "pool_pair": "WMATIC/USDC",
        "pool_fee_tier_bps": 5,
        "data_granularity": "5m",
        "rsi_length": 14,
        "upper_cross": 55,
        "lower_cross": 45,
        "neutral_min": 45,
        "neutral_max": 55,
        "startup_requires_first_cross": True,
        "warmup_from_history": True,
        "buy_usdc_fraction": 0.95,
        "usdc_buffer_fraction": 0.05,
        "sell_wmatic_fraction": 1.0,
        "cooldown_confirmed_candles": 1,
        "max_slippage_bps": 30,
        "skip_if_price_impact_bps_gt": 30,
        "single_position_only": True,
        "allow_scale_in": False,
        "allow_scale_out": False,
        "active_asset_if_both_present": "larger_usd_value",
        "min_quote_trade_fraction": 0.01,
        "min_base_trade_amount": 0.0001,
        "force_action": "",
    }


@pytest.fixture
def strategy(config: dict) -> TASwapRSIStrategy:
    return TASwapRSIStrategy(config=config, chain="polygon", wallet_address="0x" + "1" * 40)


def _market(
    *,
    minute: int,
    rsi: str,
    quote_balance: str = "1000",
    quote_balance_usd: str = "1000",
    base_balance: str = "0",
    base_balance_usd: str = "0",
    price: str = "1",
    buy_impact_bps: int = 10,
    sell_impact_bps: int = 10,
) -> _Market:
    return _Market(
        timestamp=datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC) + timedelta(minutes=minute),
        rsi=Decimal(rsi),
        price=Decimal(price),
        quote_balance=Decimal(quote_balance),
        quote_balance_usd=Decimal(quote_balance_usd),
        base_balance=Decimal(base_balance),
        base_balance_usd=Decimal(base_balance_usd),
        buy_impact_bps=buy_impact_bps,
        sell_impact_bps=sell_impact_bps,
    )


def _intent_type(intent) -> str:
    return getattr(intent.intent_type, "value", str(intent.intent_type))


def test_startup_requires_first_cross_event(strategy: TASwapRSIStrategy) -> None:
    intent = strategy.decide(_market(minute=6, rsi="60"))
    assert _intent_type(intent) == "HOLD"
    assert strategy.prev_zone == "above"


def test_buy_when_rsi_above_without_neutral_cross(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "above"
    intent = strategy.decide(_market(minute=10, rsi="56", quote_balance="100", quote_balance_usd="100"))
    assert _intent_type(intent) == "SWAP"
    assert intent.from_token == "USDC"
    assert intent.to_token == "WMATIC"
    assert intent.amount == Decimal("95")
    assert intent.max_slippage == Decimal("0.003")
    assert intent.max_price_impact == Decimal("0.003")


def test_sell_when_rsi_below_without_neutral_cross(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "below"
    intent = strategy.decide(_market(minute=10, rsi="44", base_balance="5", base_balance_usd="5", quote_balance="0", quote_balance_usd="0"))
    assert _intent_type(intent) == "SWAP"
    assert intent.from_token == "WMATIC"
    assert intent.to_token == "USDC"
    assert intent.amount == "all"


def test_no_trade_inside_neutral(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "above"
    intent = strategy.decide(_market(minute=12, rsi="50"))
    assert _intent_type(intent) == "HOLD"
    assert strategy.prev_zone == "neutral"


def test_repeat_above_zone_still_allows_buy(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "above"
    intent = strategy.decide(_market(minute=15, rsi="60"))
    assert _intent_type(intent) == "SWAP"
    assert intent.from_token == "USDC"
    assert intent.to_token == "WMATIC"


def test_no_buy_while_active_wmatic(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "neutral"
    intent = strategy.decide(
        _market(minute=20, rsi="56", quote_balance="50", quote_balance_usd="50", base_balance="200", base_balance_usd="200")
    )
    assert _intent_type(intent) == "HOLD"


def test_no_sell_while_active_usdc(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "neutral"
    intent = strategy.decide(
        _market(minute=20, rsi="44", quote_balance="200", quote_balance_usd="200", base_balance="10", base_balance_usd="10")
    )
    assert _intent_type(intent) == "HOLD"


def test_cooldown_blocks_next_confirmed_candle(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "neutral"
    buy_market = _market(minute=20, rsi="56", quote_balance="100", quote_balance_usd="100")
    buy_intent = strategy.decide(buy_market)
    strategy.on_intent_executed(buy_intent, True, SimpleNamespace(extracted_data={}))

    strategy.prev_zone = "neutral"
    blocked = strategy.decide(_market(minute=25, rsi="44", base_balance="100", base_balance_usd="100", quote_balance="0", quote_balance_usd="0"))
    assert _intent_type(blocked) == "HOLD"

    strategy.prev_zone = "neutral"
    allowed = strategy.decide(_market(minute=30, rsi="44", base_balance="100", base_balance_usd="100", quote_balance="0", quote_balance_usd="0"))
    assert _intent_type(allowed) == "SWAP"


def test_price_impact_guard_blocks_trade(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "neutral"
    intent = strategy.decide(_market(minute=35, rsi="56", buy_impact_bps=31))
    assert _intent_type(intent) == "HOLD"


def test_larger_usd_asset_selected_when_both_present(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "neutral"
    strategy.decide(_market(minute=40, rsi="56", quote_balance_usd="100", base_balance="200", base_balance_usd="200"))
    assert strategy.active_asset == "WMATIC"


def test_force_action_supports_buy_and_sell(config: dict) -> None:
    buy_strategy = TASwapRSIStrategy(
        config={**config, "force_action": "buy"},
        chain="polygon",
        wallet_address="0x" + "2" * 40,
    )
    buy_intent = buy_strategy.decide(_market(minute=45, rsi="50", quote_balance="100", quote_balance_usd="100"))
    assert _intent_type(buy_intent) == "SWAP"
    assert buy_intent.from_token == "USDC"

    sell_strategy = TASwapRSIStrategy(
        config={**config, "force_action": "sell"},
        chain="polygon",
        wallet_address="0x" + "3" * 40,
    )
    sell_intent = sell_strategy.decide(_market(minute=45, rsi="50", quote_balance="0", quote_balance_usd="0", base_balance="10", base_balance_usd="10"))
    assert _intent_type(sell_intent) == "SWAP"
    assert sell_intent.from_token == "WMATIC"


def test_metrics_and_cycle_tracking(strategy: TASwapRSIStrategy) -> None:
    strategy.prev_zone = "neutral"
    buy_intent = strategy.decide(_market(minute=50, rsi="56", quote_balance="100", quote_balance_usd="100", price="1"))
    strategy.on_intent_executed(
        buy_intent,
        True,
        SimpleNamespace(extracted_data={"fees_paid": "0.2", "slippage_paid": "0.1"}),
    )

    strategy.prev_zone = "neutral"
    sell_intent = strategy.decide(
        _market(
            minute=60,
            rsi="44",
            quote_balance="0",
            quote_balance_usd="0",
            base_balance="95",
            base_balance_usd="95",
            price="1.2",
        )
    )
    strategy.on_intent_executed(sell_intent, True, SimpleNamespace(extracted_data={}))

    assert strategy.metrics["swap_count"] == 2
    assert strategy.metrics["entry_price"] == "1"
    assert strategy.metrics["exit_price"] == "1.2"
    assert strategy.metrics["rsi_at_entry"] == "56"
    assert strategy.metrics["rsi_at_exit"] == "44"
    assert strategy.metrics["fees_paid"] == Decimal("0.2")
    assert strategy.metrics["slippage_paid"] == Decimal("0.1")
    assert len(strategy.metrics["realized_pnl_per_cycle"]) == 1
    assert len(strategy.metrics["realized_usdc_after_cycle"]) == 1


def test_persistent_state_round_trip(config: dict) -> None:
    strategy = TASwapRSIStrategy(config=config, chain="polygon", wallet_address="0x" + "4" * 40)
    strategy.prev_zone = "below"
    strategy.metrics["swap_count"] = 7
    strategy.metrics["fees_paid"] = Decimal("1.23")
    state = strategy.get_persistent_state()

    restored = TASwapRSIStrategy(config=config, chain="polygon", wallet_address="0x" + "5" * 40)
    restored.load_persistent_state(state)

    assert restored.prev_zone == "below"
    assert restored.metrics["swap_count"] == 7
    assert restored.metrics["fees_paid"] == Decimal("1.23")


def test_teardown_methods(strategy: TASwapRSIStrategy) -> None:
    with_position = _market(
        minute=0,
        rsi="50",
        quote_balance="0",
        quote_balance_usd="0",
        base_balance="3",
        base_balance_usd="3",
    )
    strategy.create_market_snapshot = lambda: with_position

    summary = strategy.get_open_positions()
    assert len(summary.positions) == 1

    intents = strategy.generate_teardown_intents(mode=TeardownMode.SOFT, market=with_position)
    assert len(intents) == 1
    assert intents[0].from_token == "WMATIC"
    assert intents[0].to_token == "USDC"

    flat = _market(minute=0, rsi="50")
    flat_intents = strategy.generate_teardown_intents(mode=TeardownMode.SOFT, market=flat)
    assert flat_intents == []
