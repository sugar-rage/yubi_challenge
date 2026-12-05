from __future__ import annotations

from datetime import date
from decimal import Decimal

from pydantic import Field, field_validator, model_validator

from .common import FrozenModel, as_decimal
from .instrument import AssetClass


class AssetClassBand(FrozenModel):
    asset_class: AssetClass
    minimum_weight: Decimal = Decimal("0")
    maximum_weight: Decimal = Decimal("1")

    @field_validator("minimum_weight", "maximum_weight", mode="before")
    @classmethod
    def _weights(cls, value):
        value = as_decimal(value)
        if value < 0 or value > 1:
            raise ValueError("Weights must be between 0 and 1")
        return value

    @model_validator(mode="after")
    def _valid_band(self):
        if self.minimum_weight > self.maximum_weight:
            raise ValueError("minimum_weight cannot exceed maximum_weight")
        return self


class PolicyConstraints(FrozenModel):
    client_id: str = Field(min_length=1, max_length=64)
    policy_version: str = Field(min_length=1, max_length=40)
    effective_date: date
    max_instrument_risk_tier: int = Field(ge=1, le=5)
    max_single_instrument_weight: Decimal = Decimal("0.35")
    min_cash_weight: Decimal = Decimal("0.02")
    min_liquid_weight: Decimal = Decimal("0.10")
    max_turnover_weight: Decimal = Decimal("0.50")
    minimum_trade_notional: Decimal = Decimal("10")
    allow_short: bool = False
    allow_leverage: bool = False
    restricted_instrument_ids: frozenset[str] = frozenset()
    restricted_asset_classes: frozenset[AssetClass] = frozenset()
    asset_class_bands: tuple[AssetClassBand, ...]

    @field_validator(
        "max_single_instrument_weight", "min_cash_weight", "min_liquid_weight",
        "max_turnover_weight", mode="before"
    )
    @classmethod
    def _ratio_fields(cls, value):
        value = as_decimal(value)
        if value < 0 or value > 1:
            raise ValueError("Ratio fields must be between 0 and 1")
        return value

    @field_validator("minimum_trade_notional", mode="before")
    @classmethod
    def _notional(cls, value):
        value = as_decimal(value)
        if value < 0:
            raise ValueError("minimum_trade_notional must be non-negative")
        return value

    @field_validator("restricted_instrument_ids", mode="before")
    @classmethod
    def _freeze_instruments(cls, value):
        return frozenset(value or ())

    @field_validator("restricted_asset_classes", mode="before")
    @classmethod
    def _freeze_classes(cls, value):
        return frozenset(value or ())

    @field_validator("asset_class_bands", mode="before")
    @classmethod
    def _freeze_bands(cls, value):
        return tuple(value or ())

    @model_validator(mode="after")
    def _check_bands_feasible(self):
        classes = [band.asset_class for band in self.asset_class_bands]
        if len(classes) != len(set(classes)):
            raise ValueError("Only one band per asset class is allowed")
        expected_classes = set(AssetClass)
        if set(classes) != expected_classes:
            missing = sorted(asset_class.value for asset_class in expected_classes - set(classes))
            raise ValueError(f"Explicit bands are required for every asset class; missing: {missing}")
        if self.allow_short or self.allow_leverage:
            raise ValueError("Stage 1 does not implement short selling or leverage")
        if sum((b.minimum_weight for b in self.asset_class_bands), Decimal("0")) > 1:
            raise ValueError("Sum of minimum asset-class weights cannot exceed 1")
        if sum((b.maximum_weight for b in self.asset_class_bands), Decimal("0")) < 1:
            raise ValueError("Sum of maximum asset-class weights must be at least 1")
        if self.min_cash_weight > next(
            b.maximum_weight for b in self.asset_class_bands if b.asset_class == AssetClass.CASH
        ):
            raise ValueError("min_cash_weight exceeds the maximum CASH asset-class band")
        return self

    def band_for(self, asset_class: AssetClass) -> AssetClassBand | None:
        return next((b for b in self.asset_class_bands if b.asset_class == asset_class), None)
