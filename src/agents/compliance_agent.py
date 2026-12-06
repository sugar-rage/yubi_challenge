from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from src.agents.market_agent import MarketResearchOutput
from src.engine.costs import ExecutionCostModel
from src.engine.validator import Validator
from src.models.agents import ComplianceAssessment, StructuredViolation, TradeIntent
from src.models.client import ClientProfile
from src.models.instrument import Instrument
from src.models.orders import Order, OrderBatch
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState
from src.models.receipts import Violation

REMEDIATION_GUIDANCE: dict[str, str] = {
    "TURNOVER_LIMIT": "Scale down order quantities proportionally to fit within max_turnover_weight.",
    "INSUFFICIENT_CASH": "Trim buy orders so net cash remains non-negative after estimated fees.",
    "MIN_CASH_WEIGHT": "Reduce buy orders or increase liquid sells to maintain minimum cash floor.",
    "MIN_LIQUID_WEIGHT": "Reduce illiquid purchases or raise cash/high-liquidity holdings.",
    "SINGLE_INSTRUMENT_CONCENTRATION": "Trim buys or sell overweight shares to stay below max_single_instrument_weight.",
    "ASSET_CLASS_BAND_MAX": "Reduce buys in the breaching asset class below its upper band.",
    "ASSET_CLASS_BAND_MIN": "Cancel optional sells in the under-allocated asset class.",
    "UNSUITABLE_INSTRUMENT": "Remove buy order exceeding client risk-tier suitability.",
    "RESTRICTED_INSTRUMENT": "Remove buy order on restricted instrument; only sell remediation is permitted.",
    "RESTRICTED_ASSET_CLASS": "Remove buy order on restricted asset class; only sell remediation is permitted.",
    "INSTRUMENT_NOT_TRADEABLE": "Remove order on halted or suspended instrument.",
    "MINIMUM_TRADE_NOTIONAL": "Drop dust order below minimum_trade_notional.",
    "WORSENED": "Remove trades that worsen an existing passive breach.",
    "EXECUTION_COST": "Trim buys or build fee buffer so execution costs do not push positions over limits.",
    "NO_BREACH_REDUCTION": "Switch to remediation-only sells that strictly reduce pre-existing breaches.",
}


def enrich_violation(violation: Violation) -> StructuredViolation:
    guidance = REMEDIATION_GUIDANCE.get(
        violation.rule_id,
        "Adjust or remove the offending order to satisfy policy and portfolio invariants.",
    )
    return StructuredViolation.from_violation(violation, guidance)


class ComplianceAgent:
    """Dry-run compliance assessment using a scratch Stage 1 Validator at decision-day prices.

    Never issues execution receipts for day t+1; day-d execution always revalidates
    against the real Validator and Ledger using day-d execution prices.
    """

    def __init__(self, cost_model: ExecutionCostModel | None = None) -> None:
        self._cost_model = cost_model or ExecutionCostModel()

    def assess(
        self,
        intent: TradeIntent,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: Sequence[Instrument],
        market_research: MarketResearchOutput,
    ) -> ComplianceAssessment:
        if not intent.orders:
            nav = portfolio.market_value(market_research.snapshot.closing_prices)
            return ComplianceAssessment(
                approved=True,
                violations=(),
                unresolved_passive_breaches=(),
                projected_cash=portfolio.cash,
                projected_nav=nav,
                summary="NO_OP intent requires no trades",
            )

        decision_day = market_research.snapshot.decision_day
        batch = OrderBatch(
            batch_id=f"DRYRUN-{client.client_id}-{decision_day}",
            client_id=client.client_id,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            price_book_day=decision_day,
            orders=tuple(
                Order(
                    instrument_id=item.instrument_id,
                    side=item.side,
                    quantity=item.quantity,
                    reference_price=item.reference_price,
                )
                for item in intent.orders
            ),
        )
        # Isolated scratch Validator prevents polluting the execution Validator registry.
        scratch_validator = Validator(cost_model=self._cost_model)
        price_book = market_research.market_view.price_book(decision_day)
        receipt = scratch_validator.validate(
            batch, client, policy, portfolio, tuple(instruments), price_book
        )
        structured_violations = tuple(enrich_violation(v) for v in receipt.violations)
        structured_passive = tuple(enrich_violation(v) for v in receipt.unresolved_passive_breaches)
        summary = (
            f"Dry-run approved ({len(batch.orders)} order(s))"
            if receipt.approved
            else "Dry-run rejected: " + "; ".join(v.rule_id for v in structured_violations)
        )
        return ComplianceAssessment(
            approved=receipt.approved,
            violations=structured_violations,
            unresolved_passive_breaches=structured_passive,
            projected_cash=receipt.projected_cash,
            projected_nav=receipt.projected_nav,
            summary=summary[:300],
        )

