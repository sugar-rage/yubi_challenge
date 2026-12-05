from __future__ import annotations

from decimal import Decimal

from pydantic import Field, field_validator, model_validator

from .common import FrozenModel, as_decimal, validate_nonnegative_decimal, validate_positive_decimal


class Holding(FrozenModel):
    instrument_id: str = Field(min_length=1, max_length=64)
    quantity: Decimal

    @field_validator("quantity", mode="before")
    @classmethod
    def _quantity(cls, value):
        return validate_nonnegative_decimal(as_decimal(value))


class PortfolioState(FrozenModel):
    client_id: str = Field(min_length=1, max_length=64)
    version: int = Field(ge=0)
    cash: Decimal
    holdings: tuple[Holding, ...] = ()

    @field_validator("cash", mode="before")
    @classmethod
    def _cash(cls, value):
        return validate_nonnegative_decimal(as_decimal(value))

    @field_validator("holdings", mode="before")
    @classmethod
    def _holdings_tuple(cls, value):
        return tuple(value or ())

    @model_validator(mode="after")
    def _unique_holdings(self):
        ids = [holding.instrument_id for holding in self.holdings]
        if len(ids) != len(set(ids)):
            raise ValueError("Portfolio holdings must not contain duplicate instrument IDs")
        return self

    def quantity_of(self, instrument_id: str) -> Decimal:
        holding = next((h for h in self.holdings if h.instrument_id == instrument_id), None)
        return holding.quantity if holding else Decimal("0")

    def quantity_map(self) -> dict[str, Decimal]:
        return {holding.instrument_id: holding.quantity for holding in self.holdings}

    def market_value(self, price_map: dict[str, Decimal]) -> Decimal:
        return self.cash + sum(
            (h.quantity * price_map[h.instrument_id] for h in self.holdings), Decimal("0")
        )


class PriceQuote(FrozenModel):
    instrument_id: str = Field(min_length=1, max_length=64)
    price: Decimal
    as_of_day: int = Field(ge=0)

    @field_validator("price", mode="before")
    @classmethod
    def _price(cls, value):
        return validate_positive_decimal(as_decimal(value))


class PriceBook(FrozenModel):
    as_of_day: int = Field(ge=0)
    quotes: tuple[PriceQuote, ...]

    @field_validator("quotes", mode="before")
    @classmethod
    def _quotes_tuple(cls, value):
        return tuple(value or ())

    @model_validator(mode="after")
    def _unique_quotes(self):
        ids = [q.instrument_id for q in self.quotes]
        if len(ids) != len(set(ids)):
            raise ValueError("PriceBook must contain one quote per instrument")
        if any(q.as_of_day != self.as_of_day for q in self.quotes):
            raise ValueError("All quotes must have the PriceBook as_of_day")
        return self

    def price_map(self) -> dict[str, Decimal]:
        return {quote.instrument_id: quote.price for quote in self.quotes}
