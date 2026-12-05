from __future__ import annotations

from decimal import Decimal, ROUND_UP

from pydantic import Field, field_validator

from src.models.common import FrozenModel, as_decimal, validate_positive_decimal
from src.models.instrument import Instrument, LiquidityTier
from src.models.orders import Order, OrderBatch
from src.models.receipts import EstimatedCosts, OrderCost

BPS = Decimal("10000")
CENT = Decimal("0.01")


class ExecutionCostModel(FrozenModel):
    commission_bps: Decimal = Decimal("5")
    half_spread_bps_high: Decimal = Decimal("5")
    half_spread_bps_medium: Decimal = Decimal("10")
    half_spread_bps_low: Decimal = Decimal("15")
    half_spread_bps_very_low: Decimal = Decimal("20")
    base_slippage_bps: Decimal = Decimal("1")
    linear_slippage_bps_per_1pct_nav: Decimal = Decimal("2")

    @field_validator(
        "commission_bps", "half_spread_bps_high", "half_spread_bps_medium",
        "half_spread_bps_low", "half_spread_bps_very_low", "base_slippage_bps",
        "linear_slippage_bps_per_1pct_nav", mode="before"
    )
    @classmethod
    def _bps_nonnegative(cls, value):
        value = as_decimal(value)
        if value < 0:
            raise ValueError("Cost basis points must be non-negative")
        return value

    def half_spread_bps(self, tier: LiquidityTier) -> Decimal:
        return {
            LiquidityTier.HIGH: self.half_spread_bps_high,
            LiquidityTier.MEDIUM: self.half_spread_bps_medium,
            LiquidityTier.LOW: self.half_spread_bps_low,
            LiquidityTier.VERY_LOW: self.half_spread_bps_very_low,
        }[tier]

    def estimate(self, batch: OrderBatch, instruments: dict[str, Instrument], nav: Decimal) -> EstimatedCosts:
        nav = validate_positive_decimal(as_decimal(nav))
        items: list[OrderCost] = []
        for order in batch.orders:
            if not isinstance(order.instrument_id, str) or not order.instrument_id.strip():
                raise ValueError("Order instrument_id must be a non-empty string")
            if order.instrument_id not in instruments:
                raise ValueError(f"Unknown instrument in cost estimation: {order.instrument_id}")
            quantity = validate_positive_decimal(as_decimal(order.quantity))
            reference_price = validate_positive_decimal(as_decimal(order.reference_price))
            instrument = instruments[order.instrument_id]
            notional = quantity * reference_price
            commission = (notional * self.commission_bps / BPS).quantize(CENT, rounding=ROUND_UP)
            spread = (notional * self.half_spread_bps(instrument.liquidity_tier) / BPS).quantize(CENT, rounding=ROUND_UP)
            # Linear, deterministic, conservative impact proxy: grows with order size/NAV.
            size_fraction = notional / nav
            slippage_bps = self.base_slippage_bps + self.linear_slippage_bps_per_1pct_nav * (size_fraction * 100)
            slippage = (notional * slippage_bps / BPS).quantize(CENT, rounding=ROUND_UP)
            total = commission + spread + slippage
            items.append(OrderCost(
                instrument_id=order.instrument_id, side=order.side.value,
                quantity=quantity, notional=notional, commission=commission,
                spread=spread, slippage=slippage, total_cost=total,
            ))
        total_cost = sum((item.total_cost for item in items), Decimal("0"))
        return EstimatedCosts(items=tuple(items), total_cost=total_cost)
