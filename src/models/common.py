from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class FrozenModel(BaseModel):
    """Pydantic model with immutable attributes and strict decimal serialization."""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


def as_decimal(value: Decimal | int | float | str) -> Decimal:
    """Convert through str to avoid importing binary float artifacts."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid Decimal")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, float):
        result = Decimal(str(value))
    else:
        result = Decimal(value)
    if not result.is_finite():
        raise ValueError("Decimal values must be finite")
    return result


def validate_nonnegative_decimal(value: Decimal) -> Decimal:
    value = as_decimal(value)
    if value < 0:
        raise ValueError("Value must be non-negative")
    return value


def validate_positive_decimal(value: Decimal) -> Decimal:
    value = as_decimal(value)
    if value <= 0:
        raise ValueError("Value must be greater than zero")
    return value
