from datetime import date
from decimal import Decimal

import pytest

from src.agents.market_agent import MarketResearchAgent
from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.execution import (
    ExecutionEngine,
    ExecutionStatus,
    build_execution_price_book,
)
from src.engine.ledger import Ledger, LedgerError
from src.engine.validator import Validator
from src.models import (
    ClientProfile,
    OrderSide,
    RiskProfile,
    TradeIntent,
    TradeIntentItem,
    TradeIntentStatus,
)


def _setup(seed=42):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=seed, warmup_days=60, live_days=10)).generate()
    client = ClientProfile(
        client_id="C-EXEC",
        risk_profile=RiskProfile.MODERATE,
        investment_horizon_years=8,
        initial_capital=Decimal("100000"),
        investment_goal="Balanced growth",
    )
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    validator = Validator()
    ledger = Ledger(validator=validator)
    ledger.open_account(client)
    engine = ExecutionEngine(validator=validator, ledger=ledger)
    return feed, client, policy, validator, ledger, engine


def test_t_to_t_plus_1_execution_uses_actual_next_day_open_prices():
    feed, client, policy, validator, ledger, engine = _setup()
    # Decision at d-1 = 59, execution at d = 60
    view_59 = feed.view(59)
    m_out = MarketResearchAgent().analyze(view_59)
    close_59 = m_out.snapshot.closing_prices["EQ_LC_BROAD"]

    intent = TradeIntent(
        client_id=client.client_id,
        decision_day=59,
        execution_day=60,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        status=TradeIntentStatus.PROPOSED,
        orders=(
            TradeIntentItem(
                instrument_id="EQ_LC_BROAD",
                side=OrderSide.BUY,
                quantity=Decimal("100"),
                reference_price=close_59,
                reason="rebalance",
            ),
        ),
        target_weights={"EQ_LC_BROAD": 0.10},
        target_cash_weight=0.90,
        rationale="Initial buy",
    )

    day_60_snap = feed.all_snapshots()[60]
    exec_pb = build_execution_price_book(day_60_snap)
    assert exec_pb.as_of_day == 60
    assert exec_pb.price_map()["EQ_LC_BROAD"] == day_60_snap.bar_map()["EQ_LC_BROAD"].open

    out = engine.execute_intent(intent, client, policy, feed.instruments, exec_pb)
    assert out.status == ExecutionStatus.COMMITTED
    assert out.batch is not None
    assert out.batch.price_book_day == 60
    assert out.batch.orders[0].reference_price == day_60_snap.bar_map()["EQ_LC_BROAD"].open
    assert out.receipt is not None and out.receipt.approved
    assert len(ledger.transactions) == 1
    assert ledger.transactions[0].validation_receipt_id == out.receipt.receipt_id


def test_vwap_fabrication_is_prohibited():
    feed, *_ = _setup()
    with pytest.raises(NotImplementedError, match="VWAP"):
        build_execution_price_book(feed.all_snapshots()[60], use_vwap=True)


def test_stale_day_or_rejected_execution_never_mutates_ledger():
    feed, client, policy, validator, ledger, engine = _setup()
    day_60_snap = feed.all_snapshots()[60]
    exec_pb_60 = build_execution_price_book(day_60_snap)

    # Intent built for day 60 cannot be executed against day 61 PriceBook.
    intent_60 = TradeIntent(
        client_id=client.client_id,
        decision_day=59,
        execution_day=60,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        status=TradeIntentStatus.PROPOSED,
        orders=(
            TradeIntentItem(
                instrument_id="EQ_LC_BROAD",
                side=OrderSide.BUY,
                quantity=Decimal("50"),
                reference_price=feed.view(59).closing_price("EQ_LC_BROAD"),
                reason="rebalance",
            ),
        ),
        target_weights={"EQ_LC_BROAD": 0.05},
        target_cash_weight=0.95,
        rationale="Test",
    )
    exec_pb_61 = build_execution_price_book(feed.all_snapshots()[61])
    with pytest.raises(ValueError, match="Execution day mismatch"):
        engine.execute_intent(intent_60, client, policy, feed.instruments, exec_pb_61)

    # A batch whose target exceeds single-instrument concentration (40% > 35%) gets rejected by Validator
    # and must leave ledger completely untouched.
    huge_intent = intent_60.model_copy(
        update={
            "orders": (
                TradeIntentItem(
                    instrument_id="EQ_LC_BROAD",
                    side=OrderSide.BUY,
                    quantity=Decimal("400"),
                    reference_price=feed.view(59).closing_price("EQ_LC_BROAD"),
                    reason="rebalance",
                ),
            )
        }
    )
    out = engine.execute_intent(huge_intent, client, policy, feed.instruments, exec_pb_60)
    assert out.status == ExecutionStatus.REJECTED
    assert out.receipt is not None and not out.receipt.approved
    assert ledger.get_portfolio(client.client_id).version == 0
    assert ledger.transactions == ()

    # Direct stale receipt check on Ledger
    valid_out = engine.execute_intent(intent_60, client, policy, feed.instruments, exec_pb_60)
    assert valid_out.status == ExecutionStatus.COMMITTED
    with pytest.raises(LedgerError):
        ledger.commit(valid_out.batch, valid_out.receipt, client, policy, feed.instruments, exec_pb_60)

