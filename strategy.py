import logging
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from almanak.framework.data.market_snapshot import (
    BalanceUnavailableError,
    PriceUnavailableError,
    RSIUnavailableError,
    SlippageEstimateUnavailableError,
)
from almanak.framework.intents import Intent
from almanak.framework.market import MarketSnapshot
from almanak.framework.strategies import IntentStrategy, almanak_strategy
from almanak.framework.teardown import PositionInfo, PositionType, TeardownMode, TeardownPositionSummary

logger = logging.getLogger(__name__)


@almanak_strategy(
    name="TA-Swap-RSI",
    description="Momentum RSI flipper for WMATIC/USDC on Polygon Uniswap V3",
    version="1.0.0",
    author="Almanak",
    tags=["ta", "rsi", "swap", "uniswap_v3", "polygon", "momentum"],
    supported_chains=["polygon"],
    supported_protocols=["uniswap_v3"],
    intent_types=["SWAP", "HOLD"],
    default_chain="polygon",
    quote_asset="USD",
)
class TASwapRSIStrategy(IntentStrategy):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.exec_chain = str(self.get_config("chain", self.chain or "polygon"))
        self.protocol = str(self.get_config("protocol", "uniswap_v3"))
        self.base_token = str(self.get_config("base_token", "WMATIC"))
        self.quote_token = str(self.get_config("quote_token", "USDC"))
        self.pool_pair = str(self.get_config("pool_pair", f"{self.base_token}/{self.quote_token}"))
        self.pool_fee_tier_bps = int(self.get_config("pool_fee_tier_bps", 5))

        self.data_granularity = str(self.get_config("data_granularity", "5m"))
        self.rsi_length = int(self.get_config("rsi_length", 14))
        self.upper_cross = Decimal(str(self.get_config("upper_cross", 55)))
        self.lower_cross = Decimal(str(self.get_config("lower_cross", 45)))
        self.neutral_min = Decimal(str(self.get_config("neutral_min", 45)))
        self.neutral_max = Decimal(str(self.get_config("neutral_max", 55)))
        self.startup_requires_first_cross = bool(self.get_config("startup_requires_first_cross", True))
        self.warmup_from_history = bool(self.get_config("warmup_from_history", True))

        self.buy_usdc_fraction = Decimal(str(self.get_config("buy_usdc_fraction", 0.95)))
        self.usdc_buffer_fraction = Decimal(str(self.get_config("usdc_buffer_fraction", 0.05)))
        self.sell_wmatic_fraction = Decimal(str(self.get_config("sell_wmatic_fraction", 1.0)))

        self.max_slippage_bps = int(self.get_config("max_slippage_bps", 30))
        self.skip_if_price_impact_bps_gt = int(self.get_config("skip_if_price_impact_bps_gt", 30))
        self.cooldown_confirmed_candles = int(self.get_config("cooldown_confirmed_candles", 1))

        self.single_position_only = bool(self.get_config("single_position_only", True))
        self.allow_scale_in = bool(self.get_config("allow_scale_in", False))
        self.allow_scale_out = bool(self.get_config("allow_scale_out", False))
        self.active_asset_if_both_present = str(
            self.get_config("active_asset_if_both_present", "larger_usd_value")
        )

        self.min_quote_trade_fraction = Decimal(str(self.get_config("min_quote_trade_fraction", 0.01)))
        self.min_base_trade_amount = Decimal(str(self.get_config("min_base_trade_amount", 0.0001)))

        self.force_action = str(self.get_config("force_action", "") or "").strip().lower()

        self.last_processed_confirmed_candle_id: int | None = None
        self.last_trade_confirmed_candle_id: int | None = None
        self.prev_zone: str | None = None
        self.active_asset: str | None = None
        self.pending_trade_ctx: dict[str, Any] | None = None
        self._cycle_entry_usdc: Decimal | None = None

        self.metrics: dict[str, Any] = {
            "swap_count": 0,
            "entry_price": None,
            "exit_price": None,
            "rsi_at_entry": None,
            "rsi_at_exit": None,
            "fees_paid": Decimal("0"),
            "slippage_paid": Decimal("0"),
            "realized_pnl_per_cycle": [],
            "realized_usdc_after_cycle": [],
        }

    def decide(self, market: MarketSnapshot) -> Intent:
        confirmed_candle_id = self._confirmed_candle_id(market.timestamp)

        if self.force_action:
            return self._forced_intent(market, confirmed_candle_id)

        if self.last_processed_confirmed_candle_id == confirmed_candle_id:
            return Intent.hold(reason="Waiting for next confirmed 5m close")

        try:
            quote_balance = market.balance(self.quote_token)
            base_balance = market.balance(self.base_token)
            base_price = market.price(self.base_token)
            rsi_data = market.rsi(
                self.base_token,
                period=self.rsi_length,
                timeframe=self.data_granularity,
            )
        except (BalanceUnavailableError, PriceUnavailableError, RSIUnavailableError, ValueError) as exc:
            warmup_hint = " while warming RSI history" if self.warmup_from_history else ""
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.hold(reason=f"Market data unavailable{warmup_hint}: {exc}")

        rsi_value = Decimal(str(rsi_data.value))
        current_zone = self._classify_zone(rsi_value)
        active_asset = self._infer_active_asset(
            quote_balance_usd=Decimal(str(quote_balance.balance_usd)),
            base_balance_usd=Decimal(str(base_balance.balance_usd)),
        )
        self.active_asset = active_asset

        if self.prev_zone is None and self.startup_requires_first_cross:
            self.prev_zone = current_zone
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.hold(reason="Startup warmup: waiting for first neutral crossing event")

        if self._cooldown_active(confirmed_candle_id):
            self.prev_zone = current_zone
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.hold(reason="Cooldown active for one confirmed candle")

        if current_zone == "neutral":
            self.prev_zone = "neutral"
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.hold(reason="RSI in neutral zone [45,55]")

        cross_from_neutral_to_above = self.prev_zone == "neutral" and current_zone == "above"
        cross_from_neutral_to_below = self.prev_zone == "neutral" and current_zone == "below"

        if cross_from_neutral_to_above:
            if active_asset == self.base_token and self.single_position_only and not self.allow_scale_in:
                self.prev_zone = current_zone
                self.last_processed_confirmed_candle_id = confirmed_candle_id
                return Intent.hold(reason="Buy blocked: already active in WMATIC")

            quote_amount = Decimal(str(quote_balance.balance))
            buy_amount = quote_amount * self.buy_usdc_fraction
            if quote_amount <= Decimal("0") or buy_amount < quote_amount * self.min_quote_trade_fraction:
                self.prev_zone = current_zone
                self.last_processed_confirmed_candle_id = confirmed_candle_id
                return Intent.hold(reason="Buy blocked: insufficient USDC")

            if not self._price_impact_ok(
                market=market,
                token_in=self.quote_token,
                token_out=self.base_token,
                amount=buy_amount,
            ):
                self.prev_zone = current_zone
                self.last_processed_confirmed_candle_id = confirmed_candle_id
                return Intent.hold(reason="Buy skipped: estimated price impact exceeds 30 bps")

            self.pending_trade_ctx = {
                "side": "buy",
                "candle_id": confirmed_candle_id,
                "rsi": str(rsi_value),
                "price": str(base_price),
                "intended_quote_amount": str(buy_amount),
            }
            self.prev_zone = current_zone
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.swap(
                from_token=self.quote_token,
                to_token=self.base_token,
                amount=buy_amount,
                max_slippage=self._slippage_decimal(),
                max_price_impact=self._slippage_decimal(),
                protocol=self.protocol,
                chain=self.exec_chain,
            )

        if cross_from_neutral_to_below:
            if active_asset != self.base_token:
                self.prev_zone = current_zone
                self.last_processed_confirmed_candle_id = confirmed_candle_id
                return Intent.hold(reason="Sell blocked: active asset is USDC")
            if self.single_position_only and not self.allow_scale_out:
                base_amount = Decimal(str(base_balance.balance))
            else:
                base_amount = Decimal(str(base_balance.balance)) * self.sell_wmatic_fraction

            if base_amount < self.min_base_trade_amount:
                self.prev_zone = current_zone
                self.last_processed_confirmed_candle_id = confirmed_candle_id
                return Intent.hold(reason="Sell blocked: insufficient WMATIC")

            if not self._price_impact_ok(
                market=market,
                token_in=self.base_token,
                token_out=self.quote_token,
                amount=base_amount,
            ):
                self.prev_zone = current_zone
                self.last_processed_confirmed_candle_id = confirmed_candle_id
                return Intent.hold(reason="Sell skipped: estimated price impact exceeds 30 bps")

            self.pending_trade_ctx = {
                "side": "sell",
                "candle_id": confirmed_candle_id,
                "rsi": str(rsi_value),
                "price": str(base_price),
            }
            self.prev_zone = current_zone
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all",
                max_slippage=self._slippage_decimal(),
                max_price_impact=self._slippage_decimal(),
                protocol=self.protocol,
                chain=self.exec_chain,
            )

        self.prev_zone = current_zone
        self.last_processed_confirmed_candle_id = confirmed_candle_id
        return Intent.hold(reason="No eligible crossing signal")

    def _forced_intent(self, market: MarketSnapshot, confirmed_candle_id: int) -> Intent:
        try:
            quote_balance = market.balance(self.quote_token)
            base_balance = market.balance(self.base_token)
            base_price = market.price(self.base_token)
            rsi_data = market.rsi(self.base_token, period=self.rsi_length, timeframe=self.data_granularity)
        except (BalanceUnavailableError, PriceUnavailableError, RSIUnavailableError, ValueError) as exc:
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.hold(reason=f"Force action blocked by unavailable data: {exc}")

        rsi_value = Decimal(str(rsi_data.value))
        if self.force_action == "buy":
            quote_amount = Decimal(str(quote_balance.balance))
            buy_amount = quote_amount * self.buy_usdc_fraction
            if buy_amount <= Decimal("0"):
                return Intent.hold(reason="Force buy blocked: no USDC")
            if not self._price_impact_ok(market, self.quote_token, self.base_token, buy_amount):
                return Intent.hold(reason="Force buy skipped: estimated price impact exceeds 30 bps")
            self.pending_trade_ctx = {
                "side": "buy",
                "candle_id": confirmed_candle_id,
                "rsi": str(rsi_value),
                "price": str(base_price),
                "intended_quote_amount": str(buy_amount),
            }
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.swap(
                from_token=self.quote_token,
                to_token=self.base_token,
                amount=buy_amount,
                max_slippage=self._slippage_decimal(),
                max_price_impact=self._slippage_decimal(),
                protocol=self.protocol,
                chain=self.exec_chain,
            )

        if self.force_action == "sell":
            base_amount = Decimal(str(base_balance.balance))
            if base_amount <= Decimal("0"):
                return Intent.hold(reason="Force sell blocked: no WMATIC")
            if not self._price_impact_ok(market, self.base_token, self.quote_token, base_amount):
                return Intent.hold(reason="Force sell skipped: estimated price impact exceeds 30 bps")
            self.pending_trade_ctx = {
                "side": "sell",
                "candle_id": confirmed_candle_id,
                "rsi": str(rsi_value),
                "price": str(base_price),
            }
            self.last_processed_confirmed_candle_id = confirmed_candle_id
            return Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all",
                max_slippage=self._slippage_decimal(),
                max_price_impact=self._slippage_decimal(),
                protocol=self.protocol,
                chain=self.exec_chain,
            )

        return Intent.hold(reason=f"Unsupported force_action: {self.force_action}")

    def on_intent_executed(self, intent: Any, success: bool, result: Any) -> None:
        if not success or getattr(intent.intent_type, "value", "") != "SWAP":
            self.pending_trade_ctx = None
            return

        ctx = self.pending_trade_ctx or {}
        side = ctx.get("side")
        self.metrics["swap_count"] += 1

        fees = self._extract_decimal(result, ("fee_paid", "fees_paid", "fee_usd", "fees_usd"))
        slippage = self._extract_decimal(result, ("slippage_paid", "slippage_usd", "slippage_cost"))
        self.metrics["fees_paid"] = Decimal(str(self.metrics["fees_paid"])) + (fees or Decimal("0"))
        self.metrics["slippage_paid"] = Decimal(str(self.metrics["slippage_paid"])) + (slippage or Decimal("0"))

        if side == "buy":
            self.active_asset = self.base_token
            self.last_trade_confirmed_candle_id = int(ctx.get("candle_id", 0))
            self.metrics["entry_price"] = ctx.get("price")
            self.metrics["rsi_at_entry"] = ctx.get("rsi")
            intended = ctx.get("intended_quote_amount")
            self._cycle_entry_usdc = Decimal(str(intended)) if intended is not None else None

        elif side == "sell":
            self.active_asset = self.quote_token
            self.last_trade_confirmed_candle_id = int(ctx.get("candle_id", 0))
            self.metrics["exit_price"] = ctx.get("price")
            self.metrics["rsi_at_exit"] = ctx.get("rsi")
            realized_usdc = self._estimate_realized_usdc(ctx)
            if realized_usdc is not None:
                self.metrics["realized_usdc_after_cycle"].append(str(realized_usdc))
                if self._cycle_entry_usdc is not None:
                    self.metrics["realized_pnl_per_cycle"].append(str(realized_usdc - self._cycle_entry_usdc))
            self._cycle_entry_usdc = None

        self.pending_trade_ctx = None

    def get_open_positions(self) -> TeardownPositionSummary:
        positions: list[PositionInfo] = []
        market = self.create_market_snapshot()
        try:
            base_balance = market.balance(self.base_token)
            base_balance_amount = Decimal(str(base_balance.balance))
            if base_balance_amount > self.min_base_trade_amount:
                positions.append(
                    PositionInfo(
                        position_type=PositionType.TOKEN,
                        position_id=f"{self.base_token.lower()}_position",
                        chain=self.exec_chain,
                        protocol=self.protocol,
                        value_usd=Decimal(str(base_balance.balance_usd)),
                        details={"asset": self.base_token, "quote": self.quote_token, "pool": self.pool_pair},
                    )
                )
        except (BalanceUnavailableError, ValueError):
            logger.warning("Teardown open-position query failed due to unavailable balance data")

        return TeardownPositionSummary(
            deployment_id=getattr(self, "deployment_id", self.STRATEGY_NAME),
            timestamp=datetime.now(UTC),
            positions=positions,
        )

    def generate_teardown_intents(self, mode: TeardownMode, market: MarketSnapshot | None = None) -> list[Intent]:
        snapshot = market or self.create_market_snapshot()
        try:
            base_balance = snapshot.balance(self.base_token)
            base_balance_amount = Decimal(str(base_balance.balance))
        except (BalanceUnavailableError, ValueError):
            return []

        if base_balance_amount <= self.min_base_trade_amount:
            return []

        max_slippage = Decimal("0.03") if mode == TeardownMode.HARD else self._slippage_decimal()
        return [
            Intent.swap(
                from_token=self.base_token,
                to_token=self.quote_token,
                amount="all",
                max_slippage=max_slippage,
                protocol=self.protocol,
                chain=self.exec_chain,
            )
        ]

    def get_status(self) -> dict[str, Any]:
        return {
            "strategy": "TA-Swap-RSI",
            "chain": self.exec_chain,
            "protocol": self.protocol,
            "pair": self.pool_pair,
            "state": {
                "prev_zone": self.prev_zone,
                "active_asset": self.active_asset,
                "last_processed_confirmed_candle_id": self.last_processed_confirmed_candle_id,
                "last_trade_confirmed_candle_id": self.last_trade_confirmed_candle_id,
            },
            "metrics": {
                "swap_count": self.metrics["swap_count"],
                "entry_price": self.metrics["entry_price"],
                "exit_price": self.metrics["exit_price"],
                "rsi_at_entry": self.metrics["rsi_at_entry"],
                "rsi_at_exit": self.metrics["rsi_at_exit"],
                "fees_paid": str(self.metrics["fees_paid"]),
                "slippage_paid": str(self.metrics["slippage_paid"]),
                "realized_pnl_per_cycle": self.metrics["realized_pnl_per_cycle"],
                "realized_usdc_after_cycle": self.metrics["realized_usdc_after_cycle"],
            },
        }

    def get_persistent_state(self) -> dict[str, Any]:
        return {
            "last_processed_confirmed_candle_id": self.last_processed_confirmed_candle_id,
            "last_trade_confirmed_candle_id": self.last_trade_confirmed_candle_id,
            "prev_zone": self.prev_zone,
            "active_asset": self.active_asset,
            "pending_trade_ctx": self.pending_trade_ctx,
            "metrics": {
                **self.metrics,
                "fees_paid": str(self.metrics["fees_paid"]),
                "slippage_paid": str(self.metrics["slippage_paid"]),
            },
            "cycle_entry_usdc": str(self._cycle_entry_usdc) if self._cycle_entry_usdc is not None else None,
        }

    def load_persistent_state(self, state: dict[str, Any]) -> None:
        self.last_processed_confirmed_candle_id = state.get("last_processed_confirmed_candle_id")
        self.last_trade_confirmed_candle_id = state.get("last_trade_confirmed_candle_id")
        self.prev_zone = state.get("prev_zone")
        self.active_asset = state.get("active_asset")
        self.pending_trade_ctx = state.get("pending_trade_ctx")

        metrics = state.get("metrics") or {}
        if metrics:
            self.metrics["swap_count"] = int(metrics.get("swap_count", 0))
            self.metrics["entry_price"] = metrics.get("entry_price")
            self.metrics["exit_price"] = metrics.get("exit_price")
            self.metrics["rsi_at_entry"] = metrics.get("rsi_at_entry")
            self.metrics["rsi_at_exit"] = metrics.get("rsi_at_exit")
            self.metrics["fees_paid"] = Decimal(str(metrics.get("fees_paid", "0")))
            self.metrics["slippage_paid"] = Decimal(str(metrics.get("slippage_paid", "0")))
            self.metrics["realized_pnl_per_cycle"] = list(metrics.get("realized_pnl_per_cycle", []))
            self.metrics["realized_usdc_after_cycle"] = list(metrics.get("realized_usdc_after_cycle", []))

        cycle_entry = state.get("cycle_entry_usdc")
        self._cycle_entry_usdc = Decimal(str(cycle_entry)) if cycle_entry not in (None, "") else None

    def _confirmed_candle_id(self, ts: datetime) -> int:
        epoch = int(ts.timestamp())
        return (epoch // 300) - 1

    def _classify_zone(self, rsi_value: Decimal) -> str:
        if rsi_value > self.upper_cross:
            return "above"
        if rsi_value < self.lower_cross:
            return "below"
        if self.neutral_min <= rsi_value <= self.neutral_max:
            return "neutral"
        return "neutral"

    def _infer_active_asset(self, quote_balance_usd: Decimal, base_balance_usd: Decimal) -> str | None:
        if quote_balance_usd <= Decimal("0") and base_balance_usd <= Decimal("0"):
            return None
        if quote_balance_usd > Decimal("0") and base_balance_usd <= Decimal("0"):
            return self.quote_token
        if base_balance_usd > Decimal("0") and quote_balance_usd <= Decimal("0"):
            return self.base_token
        if self.active_asset_if_both_present == "larger_usd_value":
            return self.base_token if base_balance_usd >= quote_balance_usd else self.quote_token
        return self.quote_token

    def _cooldown_active(self, confirmed_candle_id: int) -> bool:
        if self.last_trade_confirmed_candle_id is None:
            return False
        return confirmed_candle_id <= self.last_trade_confirmed_candle_id + self.cooldown_confirmed_candles

    def _slippage_decimal(self) -> Decimal:
        return Decimal(self.max_slippage_bps) / Decimal(10000)

    def _price_impact_ok(
        self,
        market: MarketSnapshot,
        token_in: str,
        token_out: str,
        amount: Decimal,
    ) -> bool:
        try:
            envelope = market.estimate_slippage(
                token_in=token_in,
                token_out=token_out,
                amount=amount,
                chain=self.exec_chain,
                protocol=self.protocol,
            )
        except (SlippageEstimateUnavailableError, ValueError):
            return False
        price_impact_bps = int(getattr(envelope.value, "price_impact_bps", 0))
        return price_impact_bps <= self.skip_if_price_impact_bps_gt

    def _extract_decimal(self, result: Any, keys: tuple[str, ...]) -> Decimal | None:
        extracted_data = getattr(result, "extracted_data", None)
        if isinstance(extracted_data, dict):
            for key in keys:
                if key in extracted_data and extracted_data[key] is not None:
                    return Decimal(str(extracted_data[key]))
        for key in keys:
            value = getattr(result, key, None)
            if value is not None:
                return Decimal(str(value))
        return None

    def _estimate_realized_usdc(self, ctx: dict[str, Any]) -> Decimal | None:
        entry_price = self.metrics.get("entry_price")
        exit_price = ctx.get("price")
        if self._cycle_entry_usdc is None or entry_price in (None, "") or exit_price in (None, ""):
            return None

        entry_px = Decimal(str(entry_price))
        exit_px = Decimal(str(exit_price))
        if entry_px <= Decimal("0"):
            return None

        estimated_wmatic = self._cycle_entry_usdc / entry_px
        return estimated_wmatic * exit_px
