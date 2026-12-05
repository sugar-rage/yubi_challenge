from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import Field, field_validator

from .common import FrozenModel, as_decimal, validate_positive_decimal
from .instrument import AssetClass


class RiskProfile(StrEnum):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class ClientProfile(FrozenModel):
    client_id: str = Field(min_length=1, max_length=64)
    risk_profile: RiskProfile
    investment_horizon_years: int = Field(ge=1, le=80)
    initial_capital: Decimal
    investment_goal: str = Field(min_length=3, max_length=200)
    restricted_instrument_ids: frozenset[str] = frozenset()
    restricted_asset_classes: frozenset[AssetClass] = frozenset()

    @field_validator("initial_capital", mode="before")
    @classmethod
    def _capital(cls, value):
        return validate_positive_decimal(as_decimal(value))

    @property
    def max_suitable_risk_tier(self) -> int:
        return {
            RiskProfile.CONSERVATIVE: 2,
            RiskProfile.MODERATE: 4,
            RiskProfile.AGGRESSIVE: 5,
        }[self.risk_profile]

    @field_validator("restricted_instrument_ids", "restricted_asset_classes", mode="before")
    @classmethod
    def _freeze_sets(cls, value):
        return frozenset(value or ())
