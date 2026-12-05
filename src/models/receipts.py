from __future__ import annotations

from decimal import Decimal
from pydantic import Field, field_validator

from .common import FrozenModel, as_decimal, validate_nonnegative_decimal


class OrderCost(FrozenModel):
    instrument_id: str
    side: str
    quantity: Decimal
    notional: Decimal
    commission: Decimal
    spread: Decimal
    slippage: Decimal
    total_cost: Decimal

    @field_validator("quantity", "notional", "commission", "spread", "slippage", "total_cost", mode="before")
    @classmethod
    def _nonnegative(cls, value):
        return validate_nonnegative_decimal(as_decimal(value))


class EstimatedCosts(FrozenModel):
    items: tuple[OrderCost, ...]
    total_cost: Decimal

    @field_validator("items", mode="before")
    @classmethod
    def _items_tuple(cls, value):
        return tuple(value or ())

    @field_validator("total_cost", mode="before")
    @classmethod
    def _total(cls, value):
        return validate_nonnegative_decimal(as_decimal(value))


class Violation(FrozenModel):
    rule_id: str = Field(min_length=1, max_length=80)
    classification: str = Field(default="BREACH", max_length=24)
    message: str = Field(min_length=1, max_length=300)
    instrument_id: str | None = None
    asset_class: str | None = None
    actual: Decimal | None = None
    limit: Decimal | None = None
    excess_amount: Decimal = Decimal("0")

    @field_validator("actual", "limit", "excess_amount", mode="before")
    @classmethod
    def _decimal_fields(cls, value):
        if value is None:
            return None
        return as_decimal(value)


class ValidationReceipt(FrozenModel):
    receipt_id: str
    batch_id: str
    client_id: str
    portfolio_version: int
    policy_version: str
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    approved: bool
    estimated_costs: EstimatedCosts
    violations: tuple[Violation, ...] = ()
    unresolved_passive_breaches: tuple[Violation, ...] = ()
    projected_cash: Decimal
    projected_holdings: tuple[tuple[str, Decimal], ...]
    pre_trade_nav: Decimal
    projected_nav: Decimal

    @field_validator("violations", "unresolved_passive_breaches", "projected_holdings", mode="before")
    @classmethod
    def _tuple_fields(cls, value):
        return tuple(value or ())

    @field_validator("projected_cash", "pre_trade_nav", "projected_nav", mode="before")
    @classmethod
    def _financial_fields(cls, value):
        return as_decimal(value)
