from __future__ import annotations

from decimal import Decimal
from pydantic import Field, field_validator

from .common import FrozenModel, as_decimal, validate_nonnegative_decimal
from .orders import OrderSide


class Transaction(FrozenModel):
    transaction_id: str
    batch_id: str
    validation_receipt_id: str
    client_id: str
    portfolio_version: int
    instrument_id: str
    side: OrderSide
    quantity: Decimal
    reference_price: Decimal
    commission: Decimal
    spread: Decimal
    slippage: Decimal
    cash_after: Decimal

    @field_validator("quantity", "reference_price", "commission", "spread", "slippage", "cash_after", mode="before")
    @classmethod
    def _financial_fields(cls, value):
        value = as_decimal(value)
        if value < 0:
            raise ValueError("Transaction financial values must be non-negative")
        return value
