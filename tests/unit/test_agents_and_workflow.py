from datetime import date
from decimal import Decimal

from src.agents.compliance_agent import ComplianceAgent
from src.agents.market_agent import MarketResearchAgent
from src.agents.portfolio_agent import PortfolioConstructionAgent
from src.agents.rebalancing_agent import RebalancingAgent
from src.agents.risk_agent import RiskManagementAgent
from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.models import (
    AssetClass,
    AssetClassBand,
    ClientProfile,
    Holding,
    InstrumentStatus,
    OrderSide,
    PortfolioState,
    RiskProfile,
    TradeIntentStatus,
)
from src.workflow.graph import ClientDecisionGraph


def _make_client(profile: RiskProfile = RiskProfile.MODERATE, **kwargs) -> ClientProfile:
    return ClientProfile(
        client_id="C-AG-1",
        risk_profile=profile,
        investment_horizon_years=10,
        initial_capital=Decimal("100000"),
        investment_goal="Balanced growth",
        **kwargs,
    )


def test_agents_and_graph_are_deterministic():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    view = feed.view(60)
    m_agent = MarketResearchAgent()
    m1 = m_agent.analyze(view)
    m2 = m_agent.analyze(view)
    assert m1.snapshot == m2.snapshot

    client = _make_client()
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    portfolio = PortfolioState(client_id=client.client_id, version=0, cash=client.initial_capital, holdings=())

    graph = ClientDecisionGraph()
    out1 = graph.invoke(
        client=client, policy=policy, portfolio=portfolio, instruments=feed.instruments,
        market_research=m1, peak_nav=client.initial_capital, max_drawdown_so_far=0.0,
    )
    out2 = graph.invoke(
        client=client, policy=policy, portfolio=portfolio, instruments=feed.instruments,
        market_research=m2, peak_nav=client.initial_capital, max_drawdown_so_far=0.0,
    )
    assert out1.final_trade_intent == out2.final_trade_intent
    assert out1.retry_count == out2.retry_count
    assert out1.compliance == out2.compliance


def test_infeasible_risk_envelope_escalates_to_noop():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    m_out = MarketResearchAgent().analyze(feed.view(60))

    client = _make_client(restricted_asset_classes=frozenset({AssetClass.GOLD}))
    base_policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    bad_bands = tuple(
        AssetClassBand(asset_class=AssetClass.GOLD, minimum_weight="0.10", maximum_weight="0.30")
        if b.asset_class == AssetClass.GOLD
        else b
        for b in base_policy.asset_class_bands
    )
    policy = base_policy.model_copy(update={"asset_class_bands": bad_bands})
    portfolio = PortfolioState(client_id=client.client_id, version=0, cash=client.initial_capital, holdings=())

    out = ClientDecisionGraph().invoke(
        client=client, policy=policy, portfolio=portfolio, instruments=feed.instruments,
        market_research=m_out, peak_nav=client.initial_capital, max_drawdown_so_far=0.0,
    )
    assert not out.construction.is_feasible
    assert out.escalated
    assert out.final_trade_intent.status == TradeIntentStatus.NO_OP
    assert out.final_trade_intent.orders == ()


def test_retry_modifies_rejected_proposal_and_enforces_retry_limit():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    m_out = MarketResearchAgent().analyze(feed.view(60))
    client = _make_client()
    # Very tight turnover (4%) with proactive_turnover_cap=False forces initial proposal to exceed turnover,
    # triggering Retry 1 to trim orders deterministically using structured violation feedback.
    policy = build_default_policy(client, effective_date=date(2026, 12, 1)).model_copy(
        update={"max_turnover_weight": Decimal("0.04")}
    )
    portfolio = PortfolioState(client_id=client.client_id, version=0, cash=client.initial_capital, holdings=())

    rebalancer = RebalancingAgent(proactive_turnover_cap=False)
    graph = ClientDecisionGraph(rebalancing_agent=rebalancer, max_retries=2)
    out = graph.invoke(
        client=client, policy=policy, portfolio=portfolio, instruments=feed.instruments,
        market_research=m_out, peak_nav=client.initial_capital, max_drawdown_so_far=0.0,
    )
    assert out.retry_count == 1
    assert not out.escalated
    assert out.compliance is not None and out.compliance.approved
    assert out.final_trade_intent.status == TradeIntentStatus.PROPOSED

    # Now test bounded retry limit + terminal NO_OP when every compliance check rejects.
    class AlwaysRejectCompliance(ComplianceAgent):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def assess(self, intent, client, policy, portfolio, instruments, market_research):
            self.calls += 1
            res = super().assess(intent, client, policy, portfolio, instruments, market_research)
            from src.models import StructuredViolation
            fake_v = StructuredViolation(
                rule_id="TURNOVER_LIMIT",
                classification="BREACH",
                actual=Decimal("0.50"),
                limit=Decimal("0.10"),
                excess_amount=Decimal("0.40"),
                message="Forced compliance rejection",
                remediation_guidance="Scale down",
            )
            return res.model_copy(update={"approved": False, "violations": (fake_v,), "summary": "Forced reject"})

    rejector = AlwaysRejectCompliance()
    graph_max = ClientDecisionGraph(rebalancing_agent=rebalancer, compliance_agent=rejector, max_retries=2)
    out_max = graph_max.invoke(
        client=client, policy=policy, portfolio=portfolio, instruments=feed.instruments,
        market_research=m_out, peak_nav=client.initial_capital, max_drawdown_so_far=0.0,
    )
    assert out_max.retry_count == 2
    assert out_max.escalated
    assert out_max.final_trade_intent.status == TradeIntentStatus.NO_OP
    assert out_max.final_trade_intent.orders == ()
    assert rejector.calls <= 3


def test_halted_holding_is_locked_and_not_forced_into_liquidation():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    # Mark EQ_LC_BROAD as HALTED while client holds 100 shares (~10% of NAV, within caps).
    halted_instruments = tuple(
        inst.model_copy(update={"status": InstrumentStatus.HALTED})
        if inst.instrument_id == "EQ_LC_BROAD"
        else inst
        for inst in feed.instruments
    )
    m_out = MarketResearchAgent().analyze(feed.view(60))
    client = _make_client()
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    portfolio = PortfolioState(
        client_id=client.client_id,
        version=1,
        cash=Decimal("90000"),
        holdings=(Holding(instrument_id="EQ_LC_BROAD", quantity=Decimal("100")),),
    )

    out = ClientDecisionGraph().invoke(
        client=client, policy=policy, portfolio=portfolio, instruments=halted_instruments,
        market_research=m_out, peak_nav=client.initial_capital, max_drawdown_so_far=0.0,
    )
    assert "EQ_LC_BROAD" in out.risk_assessment.halted_holding_ids
    assert out.risk_assessment.envelope.is_feasible
    assert not any(it.instrument_id == "EQ_LC_BROAD" for it in out.final_trade_intent.orders)
    assert all(it.side != OrderSide.SELL or it.instrument_id != "EQ_LC_BROAD" for it in out.final_trade_intent.orders)

