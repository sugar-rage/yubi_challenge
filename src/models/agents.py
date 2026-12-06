from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import Field, field_validator

from .common import FrozenModel, as_decimal, validate_positive_decimal
from .market import MarketRegime
from .orders import OrderSide
from .receipts import Violation


class TriggerReason(StrEnum):
    SCHEDULED_WEEKLY = "scheduled_weekly"
    DRIFT_THRESHOLD = "drift_threshold"
    PASSIVE_BREACH = "passive_breach"
    DRAWDOWN_RISK = "drawdown_risk"
    REGIME_SHIFT = "regime_shift"


class MarketSnapshot(FrozenModel):
    """Daily shared market research output constructed strictly from MarketView(as_of_day=d-1)."""

    decision_day: int = Field(ge=0)
    execution_day: int = Field(ge=1)
    regime: MarketRegime
    previous_regime: MarketRegime | None = None
    regime_changed: bool = False
    market_annual_volatility: float = Field(ge=0.0)
    cash_daily_return: Decimal
    closing_prices: dict[str, Decimal]
    expected_daily_returns: dict[str, float]
    instrument_annual_volatilities: dict[str, float]

    @field_validator("cash_daily_return", mode="before")
    @classmethod
    def _finite_cash_ret(cls, value):
        return as_decimal(value)


class TradeIntentStatus(StrEnum):
    PROPOSED = "proposed"
    NO_OP = "no_op"
    ESCALATED = "escalated"


class TradeIntentItem(FrozenModel):
    """Single netted intended order sized at decision-day close prices."""

    instrument_id: str = Field(min_length=1, max_length=64)
    side: OrderSide
    quantity: Decimal
    reference_price: Decimal
    reason: str = Field(default="rebalance", min_length=1, max_length=40)

    @field_validator("quantity", "reference_price", mode="before")
    @classmethod
    def _pos_decimals(cls, value):
        return validate_positive_decimal(as_decimal(value))


class TradeIntent(FrozenModel):
    """Unvalidated, non-executable rebalance intention produced by the agent workflow."""

    client_id: str = Field(min_length=1, max_length=64)
    decision_day: int = Field(ge=0)
    execution_day: int = Field(ge=1)
    base_portfolio_version: int = Field(ge=0)
    policy_version: str = Field(min_length=1, max_length=40)
    status: TradeIntentStatus
    is_remediation_only: bool = False
    orders: tuple[TradeIntentItem, ...] = ()
    target_weights: dict[str, float]
    target_cash_weight: float
    rationale: str = Field(min_length=1, max_length=300)


class StructuredViolation(FrozenModel):
    """Violation enriched with deterministic remediation guidance for bounded retries."""

    rule_id: str = Field(min_length=1, max_length=80)
    classification: str = Field(default="BREACH", max_length=24)
    instrument_id: str | None = None
    asset_class: str | None = None
    actual: Decimal | None = None
    limit: Decimal | None = None
    excess_amount: Decimal = Decimal("0")
    message: str = Field(min_length=1, max_length=300)
    remediation_guidance: str = Field(min_length=1, max_length=300)

    @classmethod
    def from_violation(cls, violation: Violation, guidance: str) -> "StructuredViolation":
        return cls(
            rule_id=violation.rule_id,
            classification=violation.classification,
            instrument_id=violation.instrument_id,
            asset_class=violation.asset_class,
            actual=violation.actual,
            limit=violation.limit,
            excess_amount=violation.excess_amount,
            message=violation.message,
            remediation_guidance=guidance,
        )


class ComplianceAssessment(FrozenModel):
    """Result of ComplianceAgent dry-run check at decision-day prices (never an execution receipt)."""

    approved: bool
    violations: tuple[StructuredViolation, ...] = ()
    unresolved_passive_breaches: tuple[StructuredViolation, ...] = ()
    projected_cash: Decimal
    projected_nav: Decimal
    summary: str = Field(min_length=1, max_length=300)


class MonitoringResult(FrozenModel):
    """Deterministic daily monitoring snapshot for a single client."""

    client_id: str
    decision_day: int
    execution_day: int
    nav: Decimal
    current_weights: dict[str, float]
    current_cash_weight: float
    max_drift: float
    realized_volatility: float
    current_drawdown: float
    max_drawdown: float
    passive_breaches: tuple[Violation, ...] = ()
    triggers: tuple[TriggerReason, ...] = ()
    should_invoke_graph: bool

