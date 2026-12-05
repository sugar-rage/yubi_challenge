from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import Field, field_validator, model_validator

from .common import FrozenModel, as_decimal, validate_positive_decimal


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Order(FrozenModel):
    instrument_id: str = Field(min_length=1, max_length=64)
    side: OrderSide
    quantity: Decimal
    reference_price: Decimal

    @field_validator("instrument_id")
    @classmethod
    def _nonblank_instrument_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instrument_id must not be blank")
        return value

    @field_validator("quantity", "reference_price", mode="before")
    @classmethod
    def _positive_decimals(cls, value):
        return validate_positive_decimal(as_decimal(value))


class OrderBatch(FrozenModel):
    batch_id: str = Field(min_length=1, max_length=80)
    client_id: str = Field(min_length=1, max_length=64)
    base_portfolio_version: int = Field(ge=0)
    policy_version: str = Field(min_length=1, max_length=40)
    price_book_day: int = Field(ge=0)
    orders: tuple[Order, ...]

    @field_validator("orders", mode="before")
    @classmethod
    def _orders_tuple(cls, value):
        return tuple(value or ())

    @model_validator(mode="after")
    def _nonempty_and_unique_instruments(self):
        if not self.orders:
            raise ValueError("OrderBatch must contain at least one order")
        seen: set[str] = set()
        for order in self.orders:
            if order.instrument_id in seen:
                raise ValueError(
                    f"Duplicate instrument_id in OrderBatch: {order.instrument_id}; "
                    "submit at most one net order per instrument per batch"
                )
            seen.add(order.instrument_id)
        return self
