from __future__ import annotations

from enum import StrEnum

from pydantic import Field

from .common import FrozenModel


class AssetClass(StrEnum):
    EQUITY = "equity"
    GOVERNMENT_BOND = "government_bond"
    CORPORATE_BOND = "corporate_bond"
    GOLD = "gold"
    COMMODITY = "commodity"
    CASH = "cash"


class InstrumentStatus(StrEnum):
    ACTIVE = "active"
    HALTED = "halted"
    SUSPENDED = "suspended"


class LiquidityTier(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    VERY_LOW = "very_low"


class Instrument(FrozenModel):
    instrument_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    asset_class: AssetClass
    sector: str = Field(min_length=1, max_length=80)
    liquidity_tier: LiquidityTier
    risk_tier: int = Field(ge=1, le=5)
    status: InstrumentStatus = InstrumentStatus.ACTIVE

    @property
    def is_tradeable(self) -> bool:
        return self.status == InstrumentStatus.ACTIVE
