from __future__ import annotations

from decimal import Decimal

from pydantic import Field, field_validator, model_validator

from .common import FrozenModel, as_decimal, validate_nonnegative_decimal


class JournalEntry(FrozenModel):
    entry_id: str = Field(min_length=1)
    transaction_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    account: str = Field(min_length=1)
    debit: Decimal = Decimal("0")
    credit: Decimal = Decimal("0")

    @field_validator("debit", "credit", mode="before")
    @classmethod
    def _nonnegative_amount(cls, value):
        return validate_nonnegative_decimal(as_decimal(value))

    @model_validator(mode="after")
    def _one_sided_entry(self):
        if (self.debit > 0) == (self.credit > 0):
            raise ValueError("A journal line must have exactly one positive side: debit or credit")
        return self
