from .allocation import (
    AllocationOptimizerConfig,
    AllocationResult,
    AllocationStatus,
    PortfolioAllocationOptimizer,
)
from .costs import ExecutionCostModel
from .covariance import CovarianceEstimate, EWMACovarianceEngine, InsufficientHistoryError
from .execution import (
    ExecutionEngine,
    ExecutionOutcome,
    ExecutionStatus,
    LiquidityClearingInterface,
    SequentialClearingHouse,
    build_execution_price_book,
)
from .ledger import Ledger
from .risk_envelope import RiskEnvelope, RiskOverride, build_risk_envelope
from .validator import Validator

__all__ = [
    "AllocationOptimizerConfig",
    "AllocationResult",
    "AllocationStatus",
    "CovarianceEstimate",
    "EWMACovarianceEngine",
    "ExecutionCostModel",
    "ExecutionEngine",
    "ExecutionOutcome",
    "ExecutionStatus",
    "InsufficientHistoryError",
    "Ledger",
    "LiquidityClearingInterface",
    "PortfolioAllocationOptimizer",
    "PortfolioSimulator",
    "RiskEnvelope",
    "RiskOverride",
    "SequentialClearingHouse",
    "SimulationResult",
    "Validator",
    "build_execution_price_book",
    "build_risk_envelope",
    "export_simulation_outputs",
    "generate_client_cohort",
]


def __getattr__(name: str):
    if name in {
        "PortfolioSimulator",
        "SimulationResult",
        "export_simulation_outputs",
        "generate_client_cohort",
    }:
        from . import simulator

        return getattr(simulator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
