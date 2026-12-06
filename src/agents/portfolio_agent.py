from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.agents.market_agent import MarketResearchOutput
from src.agents.risk_agent import RiskAssessmentOutput
from src.engine.allocation import (
    AllocationResult,
    AllocationStatus,
    PortfolioAllocationOptimizer,
)
from src.models.instrument import Instrument


@dataclass(frozen=True)
class PortfolioConstructionOutput:
    """Target allocation and optimization diagnostics produced by PortfolioConstructionAgent."""

    allocation: AllocationResult
    is_feasible: bool
    target_weights: dict[str, float]
    target_cash_weight: float
    diagnostics: tuple[str, ...]


class PortfolioConstructionAgent:
    """Computes target weights strictly via the verified Stage 2 SLSQP optimizer and fallback."""

    def __init__(self, optimizer: PortfolioAllocationOptimizer | None = None) -> None:
        self.optimizer = optimizer or PortfolioAllocationOptimizer()

    def construct(
        self,
        instruments: Sequence[Instrument],
        market_research: MarketResearchOutput,
        risk_assessment: RiskAssessmentOutput,
        *,
        force_solver_failure: bool = False,
    ) -> PortfolioConstructionOutput:
        result = self.optimizer.optimize(
            envelope=risk_assessment.envelope,
            covariance=market_research.covariance,
            market_view=market_research.market_view,
            instruments=instruments,
            current_weights=risk_assessment.current_weights,
            expected_returns=market_research.expected_returns_vec,
            current_cash_weight=risk_assessment.current_cash_weight,
            force_solver_failure=force_solver_failure,
        )
        feasible = (
            result.status != AllocationStatus.NO_FEASIBLE_ALLOCATION
            and result.weights is not None
            and result.cash_weight is not None
        )
        return PortfolioConstructionOutput(
            allocation=result,
            is_feasible=feasible,
            target_weights=dict(result.weights or {}),
            target_cash_weight=float(result.cash_weight or 0.0),
            diagnostics=result.diagnostics,
        )

