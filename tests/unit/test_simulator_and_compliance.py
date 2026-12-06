from datetime import date
from decimal import Decimal

from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.simulator import PortfolioSimulator, generate_client_cohort
from src.models import ClientProfile, RiskProfile


def test_simulation_seed_determinism_and_triggers():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=25)).generate()
    cohort = generate_client_cohort(num_clients=6, seed=42)

    res1 = PortfolioSimulator(seed=42, num_clients=6, warmup_days=60, live_days=25).run(market_feed=feed, cohort=cohort)
    res2 = PortfolioSimulator(seed=42, num_clients=6, warmup_days=60, live_days=25).run(market_feed=feed, cohort=cohort)

    assert res1.aggregate_final_nav == res2.aggregate_final_nav
    assert res1.langgraph_invocations == res2.langgraph_invocations
    assert res1.total_monitoring_evaluations == 6 * 25
    assert res1.langgraph_invocations < res1.total_monitoring_evaluations
    assert res1.invariant_scan.passed
    assert res1.newly_executed_violations == 0
    assert res1.executed_unsuitable_trades == 0
    assert res1.receipt_coverage == 1.0


def test_full_50_client_500_day_simulation_meets_all_invariants_and_runtime_budget():
    result = PortfolioSimulator(seed=42, num_clients=50, warmup_days=60, live_days=500).run()

    assert result.num_clients == 50
    assert result.warmup_days == 60
    assert result.live_days == 500
    assert result.total_monitoring_evaluations == 50 * 500
    # Cadence check: LangGraph must only run on triggers, far fewer than 25,000 evaluations.
    assert 0 < result.langgraph_invocations < result.total_monitoring_evaluations

    # Zero newly executed violations & zero executed unsuitable trades & 100% receipt coverage.
    assert result.newly_executed_violations == 0
    assert result.executed_unsuitable_trades == 0
    assert result.receipt_coverage == 1.0
    assert result.invariant_scan.passed
    assert result.invariant_scan.journal_debits == result.invariant_scan.journal_credits

    # Every client NAV history has 500 finite positive values.
    assert len(result.daily_nav_history) == 50 * 500
    assert all(row["nav"] > 0.0 for row in result.daily_nav_history)

    # Full simulation must finish well within 180 seconds.
    assert result.total_runtime_seconds < 180.0


def test_simulator_handles_passive_breach_remediation_without_new_violations():
    from src.agents.market_agent import MarketResearchAgent
    from src.engine.execution import ExecutionEngine, ExecutionStatus, build_execution_price_book
    from src.engine.ledger import Ledger
    from src.engine.validator import Validator
    from src.models import Holding, MarketRegime
    from src.workflow.graph import ClientDecisionGraph

    stress_feed = SyntheticMarketGenerator(
        MarketSimulationConfig(
            seed=99,
            warmup_days=60,
            live_days=15,
            regime_schedule={
                **{d: MarketRegime.NORMAL for d in range(60)},
                **{d: MarketRegime.CRASH for d in range(60, 75)},
            },
        )
    ).generate()
    cohort = generate_client_cohort(num_clients=5, seed=99)
    res = PortfolioSimulator(seed=99, num_clients=5, warmup_days=60, live_days=15).run(
        market_feed=stress_feed, cohort=cohort
    )
    assert res.newly_executed_violations == 0
    assert res.executed_unsuitable_trades == 0
    assert res.invariant_scan.passed
    assert res.receipt_coverage == 1.0

    # Also verify passive breach remediation through ClientDecisionGraph + ExecutionEngine.
    client = ClientProfile(
        client_id="C-REM-SIM",
        risk_profile=RiskProfile.CONSERVATIVE,
        investment_horizon_years=5,
        initial_capital=Decimal("100000"),
        investment_goal="Preservation",
        restricted_instrument_ids=frozenset({"EQ_LC_BROAD"}),
    )
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    validator = Validator()
    ledger = Ledger(validator=validator)
    # Initial holding breaches restricted EQ_LC_BROAD (~45% > 35% cap too).
    ledger.open_account(
        client,
        initial_cash=Decimal("55000"),
        initial_holdings=(Holding(instrument_id="EQ_LC_BROAD", quantity=Decimal("450")),),
    )
    m_out = MarketResearchAgent().analyze(stress_feed.view(59))
    outcome = ClientDecisionGraph().invoke(
        client=client,
        policy=policy,
        portfolio=ledger.get_portfolio(client.client_id),
        instruments=stress_feed.instruments,
        market_research=m_out,
        peak_nav=client.initial_capital,
        max_drawdown_so_far=0.0,
    )
    assert outcome.risk_assessment.passive_breaches
    exec_pb = build_execution_price_book(stress_feed.all_snapshots()[60])
    exec_out = ExecutionEngine(validator=validator, ledger=ledger).execute_intent(
        outcome.final_trade_intent, client, policy, stress_feed.instruments, exec_pb
    )
    assert exec_out.status == ExecutionStatus.COMMITTED
    assert exec_out.receipt is not None and exec_out.receipt.violations == ()
    assert ledger.get_portfolio(client.client_id).quantity_of("EQ_LC_BROAD") < Decimal("450")
