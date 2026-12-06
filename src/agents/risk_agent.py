from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

import numpy as np

from src.agents.market_agent import MarketResearchOutput
from src.engine.covariance import TRADING_DAYS_PER_YEAR
from src.engine.risk_envelope import RiskEnvelope, build_risk_envelope
from src.engine.rules import evaluate_portfolio_rules
from src.models.client import ClientProfile
from src.models.instrument import Instrument
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState
from src.models.receipts import Violation


@dataclass(frozen=True)
class RiskAssessmentOutput:
    """Output of RiskManagementAgent for a single client on decision day t."""

    client_id: str
    portfolio_nav: Decimal
    current_weights: dict[str, float]
    current_cash_weight: float
    realized_portfolio_volatility: float
    current_drawdown: float
    max_drawdown: float
    passive_breaches: tuple[Violation, ...]
    halted_holding_ids: frozenset[str]
    envelope: RiskEnvelope
    risk_feedback: tuple[str, ...]


class RiskManagementAgent:
    """Evaluates realized portfolio risk, passive breaches, and dynamic RiskEnvelope."""

    def assess(
        self,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: Sequence[Instrument],
        market_research: MarketResearchOutput,
        *,
        peak_nav: Decimal,
        max_drawdown_so_far: float,
    ) -> RiskAssessmentOutput:
        inst_tuple = tuple(instruments)
        inst_map = {inst.instrument_id: inst for inst in inst_tuple}
        price_map = market_research.snapshot.closing_prices
        market_view = market_research.market_view

        nav = portfolio.market_value(price_map)
        if nav <= Decimal("0"):
            raise ValueError(f"Client {client.client_id} has non-positive NAV: {nav}")

        current_weights: dict[str, float] = {}
        for h in portfolio.holdings:
            current_weights[h.instrument_id] = float((h.quantity * price_map[h.instrument_id]) / nav)
        current_cash_weight = float(portfolio.cash / nav)

        effective_peak = max(peak_nav, nav)
        current_dd = float((effective_peak - nav) / effective_peak) if effective_peak > Decimal("0") else 0.0
        max_dd = max(float(max_drawdown_so_far), current_dd)

        w_vec = np.array(
            [current_weights.get(iid, 0.0) for iid in market_research.covariance.instrument_ids],
            dtype=np.float64,
        )
        port_daily_var = float(w_vec @ market_research.covariance.covariance_matrix @ w_vec)
        realized_vol = float(np.sqrt(max(0.0, port_daily_var)) * np.sqrt(TRADING_DAYS_PER_YEAR))

        # When mostly in cash or in a stressed regime, reflect market volatility in envelope check.
        invested_weight = float(np.sum(w_vec))
        envelope_vol = (
            realized_vol
            if invested_weight >= 0.25
            else max(realized_vol, market_research.snapshot.market_annual_volatility)
        )

        passive_breaches = evaluate_portfolio_rules(client, policy, portfolio, inst_map, price_map)
        halted_holdings = frozenset(
            h.instrument_id
            for h in portfolio.holdings
            if h.quantity > Decimal("0") and not inst_map[h.instrument_id].is_tradeable
        )

        envelope = build_risk_envelope(
            client=client,
            policy=policy,
            instruments=inst_tuple,
            current_weights=current_weights,
            market_view=market_view,
            current_volatility=envelope_vol,
            current_drawdown=current_dd,
            max_drawdown=max_dd,
            regime=market_research.snapshot.regime,
        )

        feedback: list[str] = []
        for iid in sorted(halted_holdings):
            feedback.append(
                f"Halted holding {iid} locked at weight {current_weights.get(iid, 0.0):.4f}; "
                "excluded from purchases and forced sales"
            )
        for ov in envelope.override_reasons:
            feedback.append(f"Level 2 override [{ov.code}]: {ov.description}")
        if not envelope.is_feasible:
            feedback.extend(f"Envelope infeasible: {msg}" for msg in envelope.infeasibility_reasons)

        return RiskAssessmentOutput(
            client_id=client.client_id,
            portfolio_nav=nav,
            current_weights=current_weights,
            current_cash_weight=current_cash_weight,
            realized_portfolio_volatility=realized_vol,
            current_drawdown=current_dd,
            max_drawdown=max_dd,
            passive_breaches=passive_breaches,
            halted_holding_ids=halted_holdings,
            envelope=envelope,
            risk_feedback=tuple(feedback),
        )

