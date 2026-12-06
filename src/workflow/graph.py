from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.compliance_agent import ComplianceAgent
from src.agents.market_agent import MarketResearchOutput
from src.agents.portfolio_agent import PortfolioConstructionAgent, PortfolioConstructionOutput
from src.agents.rebalancing_agent import RebalancingAgent
from src.agents.risk_agent import RiskAssessmentOutput, RiskManagementAgent
from src.models.agents import ComplianceAssessment, TradeIntent, TradeIntentStatus
from src.models.client import ClientProfile
from src.models.instrument import Instrument
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState


class ClientDecisionState(TypedDict, total=False):
    client: ClientProfile
    policy: PolicyConstraints
    portfolio: PortfolioState
    instruments: tuple[Instrument, ...]
    market_research: MarketResearchOutput
    peak_nav: Decimal
    max_drawdown_so_far: float
    force_solver_failure: bool
    max_retries: int
    retry_count: int
    risk_assessment: RiskAssessmentOutput
    construction: PortfolioConstructionOutput
    trade_intent: TradeIntent
    compliance: ComplianceAssessment
    final_trade_intent: TradeIntent
    escalation_reason: str | None


@dataclass(frozen=True)
class WorkflowOutcome:
    """Structured final output of a single LangGraph client-decision invocation."""

    risk_assessment: RiskAssessmentOutput
    construction: PortfolioConstructionOutput
    final_trade_intent: TradeIntent
    compliance: ComplianceAssessment | None
    retry_count: int
    escalated: bool
    escalation_reason: str | None


class ClientDecisionGraph:
    """Thin LangGraph StateGraph coordinating risk, optimization, rebalancing, and compliance retries."""

    def __init__(
        self,
        risk_agent: RiskManagementAgent | None = None,
        portfolio_agent: PortfolioConstructionAgent | None = None,
        rebalancing_agent: RebalancingAgent | None = None,
        compliance_agent: ComplianceAgent | None = None,
        max_retries: int = 2,
        recursion_limit: int = 20,
    ) -> None:
        if max_retries < 0 or max_retries > 2:
            raise ValueError("max_retries must be in [0, 2]")
        if recursion_limit < 8:
            raise ValueError("recursion_limit must be >= 8")
        self.risk_agent = risk_agent or RiskManagementAgent()
        self.portfolio_agent = portfolio_agent or PortfolioConstructionAgent()
        self.rebalancing_agent = rebalancing_agent or RebalancingAgent()
        self.compliance_agent = compliance_agent or ComplianceAgent()
        self.max_retries = int(max_retries)
        self.recursion_limit = int(recursion_limit)
        self._compiled = self._build_graph()

    def _risk_node(self, state: ClientDecisionState) -> dict:
        risk_out = self.risk_agent.assess(
            client=state["client"],
            policy=state["policy"],
            portfolio=state["portfolio"],
            instruments=state["instruments"],
            market_research=state["market_research"],
            peak_nav=state["peak_nav"],
            max_drawdown_so_far=state["max_drawdown_so_far"],
        )
        return {"risk_assessment": risk_out}

    def _portfolio_node(self, state: ClientDecisionState) -> dict:
        construction = self.portfolio_agent.construct(
            instruments=state["instruments"],
            market_research=state["market_research"],
            risk_assessment=state["risk_assessment"],
            force_solver_failure=bool(state.get("force_solver_failure", False)),
        )
        return {"construction": construction}

    def _rebalancing_node(self, state: ClientDecisionState) -> dict:
        retry_count = int(state.get("retry_count", 0))
        if retry_count == 0:
            intent = self.rebalancing_agent.build_initial_intent(
                client=state["client"],
                policy=state["policy"],
                portfolio=state["portfolio"],
                instruments=state["instruments"],
                market_research=state["market_research"],
                risk_assessment=state["risk_assessment"],
                construction=state["construction"],
            )
        elif retry_count == 1:
            intent = self.rebalancing_agent.adjust_from_violations(
                previous_intent=state["trade_intent"],
                violations=state["compliance"].violations,
                client=state["client"],
                policy=state["policy"],
                portfolio=state["portfolio"],
                instruments=state["instruments"],
                market_research=state["market_research"],
                risk_assessment=state["risk_assessment"],
            )
        else:
            intent = self.rebalancing_agent.build_remediation_only_intent(
                previous_intent=state["trade_intent"],
                client=state["client"],
                policy=state["policy"],
                portfolio=state["portfolio"],
                instruments=state["instruments"],
                market_research=state["market_research"],
                risk_assessment=state["risk_assessment"],
            )

        update: dict = {"trade_intent": intent}
        if intent.status != TradeIntentStatus.PROPOSED:
            update["final_trade_intent"] = intent
        return update

    def _compliance_node(self, state: ClientDecisionState) -> dict:
        assessment = self.compliance_agent.assess(
            intent=state["trade_intent"],
            client=state["client"],
            policy=state["policy"],
            portfolio=state["portfolio"],
            instruments=state["instruments"],
            market_research=state["market_research"],
        )
        update: dict = {"compliance": assessment}
        if assessment.approved:
            update["final_trade_intent"] = state["trade_intent"]
        return update

    def _prepare_retry_node(self, state: ClientDecisionState) -> dict:
        return {"retry_count": int(state.get("retry_count", 0)) + 1}

    def _escalate_node(self, state: ClientDecisionState) -> dict:
        snap = state["market_research"].snapshot
        construction = state.get("construction")
        risk_out = state["risk_assessment"]
        compliance = state.get("compliance")
        if construction is not None and not construction.is_feasible:
            reason = "Allocation infeasible under active RiskEnvelope: " + "; ".join(construction.diagnostics)
            target_w = risk_out.current_weights
            target_cash = risk_out.current_cash_weight
        else:
            reason = (
                "Exceeded max compliance retries: "
                + (compliance.summary if compliance is not None else "unknown violation")
            )
            target_w = construction.target_weights if construction is not None else risk_out.current_weights
            target_cash = construction.target_cash_weight if construction is not None else risk_out.current_cash_weight

        terminal_intent = TradeIntent(
            client_id=state["client"].client_id,
            decision_day=snap.decision_day,
            execution_day=snap.execution_day,
            base_portfolio_version=state["portfolio"].version,
            policy_version=state["policy"].policy_version,
            status=TradeIntentStatus.NO_OP,
            is_remediation_only=False,
            orders=(),
            target_weights=target_w,
            target_cash_weight=target_cash,
            rationale=f"Terminal NO_OP escalation: {reason}"[:300],
        )
        return {
            "final_trade_intent": terminal_intent,
            "escalation_reason": reason[:300],
        }

    def _route_after_portfolio(self, state: ClientDecisionState) -> str:
        if not state["construction"].is_feasible:
            return "escalate"
        return "rebalancing"

    def _route_after_rebalancing(self, state: ClientDecisionState) -> str:
        if state["trade_intent"].status != TradeIntentStatus.PROPOSED:
            if int(state.get("retry_count", 0)) > 0:
                return "escalate"
            return "done"
        return "compliance_assessment"

    def _route_after_compliance(self, state: ClientDecisionState) -> str:
        if state["compliance"].approved:
            return "done"
        if int(state.get("retry_count", 0)) < int(state.get("max_retries", self.max_retries)):
            return "prepare_retry"
        return "escalate"

    def _build_graph(self):
        graph = StateGraph(ClientDecisionState)
        graph.add_node("risk_assessment", self._risk_node)
        graph.add_node("portfolio_construction", self._portfolio_node)
        graph.add_node("rebalancing", self._rebalancing_node)
        graph.add_node("compliance_assessment", self._compliance_node)
        graph.add_node("prepare_retry", self._prepare_retry_node)
        graph.add_node("escalate", self._escalate_node)

        graph.add_edge(START, "risk_assessment")
        graph.add_edge("risk_assessment", "portfolio_construction")
        graph.add_conditional_edges(
            "portfolio_construction",
            self._route_after_portfolio,
            {"escalate": "escalate", "rebalancing": "rebalancing"},
        )
        graph.add_conditional_edges(
            "rebalancing",
            self._route_after_rebalancing,
            {"done": END, "escalate": "escalate", "compliance_assessment": "compliance_assessment"},
        )
        graph.add_conditional_edges(
            "compliance_assessment",
            self._route_after_compliance,
            {"done": END, "prepare_retry": "prepare_retry", "escalate": "escalate"},
        )
        graph.add_edge("prepare_retry", "rebalancing")
        graph.add_edge("escalate", END)
        return graph.compile()

    def invoke(
        self,
        *,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: tuple[Instrument, ...],
        market_research: MarketResearchOutput,
        peak_nav: Decimal,
        max_drawdown_so_far: float,
        force_solver_failure: bool = False,
    ) -> WorkflowOutcome:
        initial_state: ClientDecisionState = {
            "client": client,
            "policy": policy,
            "portfolio": portfolio,
            "instruments": instruments,
            "market_research": market_research,
            "peak_nav": peak_nav,
            "max_drawdown_so_far": float(max_drawdown_so_far),
            "force_solver_failure": force_solver_failure,
            "max_retries": self.max_retries,
            "retry_count": 0,
            "escalation_reason": None,
        }
        final_state = self._compiled.invoke(
            initial_state,
            config={"recursion_limit": self.recursion_limit},
        )
        escalation_reason = final_state.get("escalation_reason")
        return WorkflowOutcome(
            risk_assessment=final_state["risk_assessment"],
            construction=final_state["construction"],
            final_trade_intent=final_state["final_trade_intent"],
            compliance=final_state.get("compliance"),
            retry_count=int(final_state.get("retry_count", 0)),
            escalated=escalation_reason is not None,
            escalation_reason=escalation_reason,
        )

