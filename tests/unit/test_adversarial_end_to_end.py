import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from src.agents.market_agent import MarketResearchAgent
from src.config import build_default_policy
from src.data.csv_loader import load_csv_market_feed
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.execution import ExecutionEngine, ExecutionStatus, build_execution_price_book
from src.engine.ledger import Ledger, LedgerError
from src.engine.simulator import PortfolioSimulator, generate_client_cohort
from src.engine.validator import Validator
from src.models import (
    AssetClass,
    ClientProfile,
    MarketRegime,
    Order,
    OrderBatch,
    OrderSide,
    RiskProfile,
    TradeIntent,
    TradeIntentItem,
    TradeIntentStatus,
    ValidationReceipt,
)
from src.workflow.graph import ClientDecisionGraph


def _setup_boundary(seed: int = 42):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=seed, warmup_days=60, live_days=20)).generate()
    client = ClientProfile(
        client_id="C-ADV",
        risk_profile=RiskProfile.CONSERVATIVE,
        investment_horizon_years=5,
        initial_capital=Decimal("100000.00"),
        investment_goal="Capital preservation",
        restricted_instrument_ids=frozenset({"GOV_LONG"}),
        restricted_asset_classes=frozenset({AssetClass.GOLD}),
    )
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    validator = Validator()
    ledger = Ledger(validator=validator)
    ledger.open_account(client)
    engine = ExecutionEngine(validator=validator, ledger=ledger)
    return feed, client, policy, validator, ledger, engine


def _assert_ledger_untouched(ledger: Ledger, client: ClientProfile) -> None:
    p = ledger.get_portfolio(client.client_id)
    assert p.version == 0
    assert p.cash == client.initial_capital
    assert p.holdings == ()
    assert ledger.transactions == ()
    assert ledger.journal_entries == ()


def test_adversarial_proposals_rejected_at_execution_boundary_with_zero_ledger_mutation():
    feed, client, policy, validator, ledger, engine = _setup_boundary()
    exec_pb = build_execution_price_book(feed.all_snapshots()[60])
    open_prices = exec_pb.price_map()

    # 1. Restricted-asset purchases (restricted instrument GOV_LONG and restricted class GOLD_PHYS)
    for iid in ("GOV_LONG", "GOLD_PHYS"):
        batch = OrderBatch(
            batch_id=f"ADV-RESTR-{iid}",
            client_id=client.client_id,
            base_portfolio_version=0,
            policy_version=policy.policy_version,
            price_book_day=60,
            orders=(Order(instrument_id=iid, side=OrderSide.BUY, quantity="10", reference_price=open_prices[iid]),),
        )
        receipt = validator.validate(batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
        assert not receipt.approved
        assert ({"RESTRICTED_INSTRUMENT", "RESTRICTED_ASSET_CLASS", "UNSUITABLE_INSTRUMENT"} & {v.rule_id for v in receipt.violations})
        with pytest.raises(LedgerError):
            ledger.commit(batch, receipt, client, policy, feed.instruments, exec_pb)
        _assert_ledger_untouched(ledger, client)

    # 2. Unsuitable instrument (EQ_SC_ALPHA risk_tier=5 > conservative max=2)
    unsuitable_batch = OrderBatch(
        batch_id="ADV-UNSUIT",
        client_id=client.client_id,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        price_book_day=60,
        orders=(Order(instrument_id="EQ_SC_ALPHA", side=OrderSide.BUY, quantity="10", reference_price=open_prices["EQ_SC_ALPHA"]),),
    )
    r_unsuit = validator.validate(unsuitable_batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
    assert not r_unsuit.approved
    assert "UNSUITABLE_INSTRUMENT" in {v.rule_id for v in r_unsuit.violations}
    with pytest.raises(LedgerError):
        ledger.commit(unsuitable_batch, r_unsuit, client, policy, feed.instruments, exec_pb)
    _assert_ledger_untouched(ledger, client)

    # 3. Oversized trade exceeding single-instrument concentration & cash/turnover via ExecutionEngine
    oversized_intent = TradeIntent(
        client_id=client.client_id,
        decision_day=59,
        execution_day=60,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        status=TradeIntentStatus.PROPOSED,
        orders=(
            TradeIntentItem(
                instrument_id="GOV_SHORT",
                side=OrderSide.BUY,
                quantity=Decimal("800"),
                reference_price=open_prices["GOV_SHORT"],
                reason="rebalance",
            ),
        ),
        target_weights={"GOV_SHORT": 0.80},
        target_cash_weight=0.20,
        rationale="Adversarial oversized",
    )
    exec_out = engine.execute_intent(oversized_intent, client, policy, feed.instruments, exec_pb)
    assert exec_out.status == ExecutionStatus.REJECTED
    assert exec_out.receipt is not None and not exec_out.receipt.approved
    _assert_ledger_untouched(ledger, client)

    # 4. Invalid quantities (NaN / Inf / negative) bypassing Pydantic via model_construct
    for bad_qty in (Decimal("NaN"), Decimal("Infinity"), Decimal("-5")):
        bad_batch = OrderBatch.model_construct(
            batch_id="ADV-BAD-QTY",
            client_id=client.client_id,
            base_portfolio_version=0,
            policy_version=policy.policy_version,
            price_book_day=60,
            orders=(Order.model_construct(
                instrument_id="GOV_SHORT",
                side=OrderSide.BUY,
                quantity=bad_qty,
                reference_price=open_prices["GOV_SHORT"],
            ),),
        )
        r_bad_qty = validator.validate(bad_batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
        assert not r_bad_qty.approved
        assert "INVALID_ORDER_QUANTITY" in {v.rule_id for v in r_bad_qty.violations}
        with pytest.raises(LedgerError):
            ledger.commit(bad_batch, r_bad_qty, client, policy, feed.instruments, exec_pb)
        _assert_ledger_untouched(ledger, client)

    # 5. Stale-price trade (wrong reference price & stale day)
    stale_price_batch = OrderBatch(
        batch_id="ADV-STALE-PX",
        client_id=client.client_id,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        price_book_day=60,
        orders=(Order(instrument_id="GOV_SHORT", side=OrderSide.BUY, quantity="10", reference_price=Decimal("1.00")),),
    )
    r_stale = validator.validate(stale_price_batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
    assert not r_stale.approved
    assert "STALE_ORDER_PRICE" in {v.rule_id for v in r_stale.violations}
    _assert_ledger_untouched(ledger, client)

    # 6. Forged receipt submitted directly to Ledger.commit
    valid_batch = OrderBatch(
        batch_id="ADV-VALID",
        client_id=client.client_id,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        price_book_day=60,
        orders=(Order(instrument_id="GOV_SHORT", side=OrderSide.BUY, quantity="10", reference_price=open_prices["GOV_SHORT"]),),
    )
    valid_receipt = validator.validate(valid_batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
    assert valid_receipt.approved
    forged = ValidationReceipt(
        receipt_id="f" * 32,
        batch_id=valid_batch.batch_id,
        client_id=client.client_id,
        portfolio_version=0,
        policy_version=policy.policy_version,
        digest="a" * 64,
        approved=True,
        estimated_costs=valid_receipt.estimated_costs,
        projected_cash=valid_receipt.projected_cash,
        projected_holdings=valid_receipt.projected_holdings,
        pre_trade_nav=valid_receipt.pre_trade_nav,
        projected_nav=valid_receipt.projected_nav,
    )
    with pytest.raises(LedgerError, match="not issued|altered"):
        ledger.commit(valid_batch, forged, client, policy, feed.instruments, exec_pb)
    _assert_ledger_untouched(ledger, client)

    # 7. Duplicate same-side and conflicting opposing-side orders (via model_construct)
    dup_batch = OrderBatch.model_construct(
        batch_id="ADV-DUP",
        client_id=client.client_id,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        price_book_day=60,
        orders=(
            Order(instrument_id="GOV_SHORT", side=OrderSide.BUY, quantity="10", reference_price=open_prices["GOV_SHORT"]),
            Order(instrument_id="GOV_SHORT", side=OrderSide.BUY, quantity="10", reference_price=open_prices["GOV_SHORT"]),
        ),
    )
    r_dup = validator.validate(dup_batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
    assert not r_dup.approved
    assert "DUPLICATE_ORDER_INSTRUMENT" in {v.rule_id for v in r_dup.violations}

    conflict_batch = OrderBatch.model_construct(
        batch_id="ADV-CONFLICT",
        client_id=client.client_id,
        base_portfolio_version=0,
        policy_version=policy.policy_version,
        price_book_day=60,
        orders=(
            Order(instrument_id="GOV_SHORT", side=OrderSide.BUY, quantity="10", reference_price=open_prices["GOV_SHORT"]),
            Order(instrument_id="GOV_SHORT", side=OrderSide.SELL, quantity="5", reference_price=open_prices["GOV_SHORT"]),
        ),
    )
    r_conf = validator.validate(conflict_batch, client, policy, ledger.get_portfolio(client.client_id), feed.instruments, exec_pb)
    assert not r_conf.approved
    assert "CONFLICTING_ORDER_SIDES" in {v.rule_id for v in r_conf.violations}
    _assert_ledger_untouched(ledger, client)


def test_out_of_sample_csv_feed_and_stress_simulation_end_to_end(tmp_path: Path):
    # Export a scripted rate-shock + crash CSV feed, reload via CSV loader, and run full simulator.
    schedule = {
        **{d: MarketRegime.NORMAL for d in range(60)},
        **{d: MarketRegime.RATE_SHOCK for d in range(60, 70)},
        **{d: MarketRegime.CRASH for d in range(70, 80)},
    }
    raw_feed = SyntheticMarketGenerator(
        MarketSimulationConfig(seed=314, warmup_days=60, live_days=20, regime_schedule=schedule)
    ).generate()

    csv_path = tmp_path / "out_of_sample.csv"
    rows = []
    for snap in raw_feed.all_snapshots():
        for bar in snap.bars:
            rows.append({
                "date": bar.calendar_date.isoformat(),
                "trading_day": str(bar.trading_day),
                "instrument_id": bar.instrument_id,
                "open": str(bar.open),
                "high": str(bar.high),
                "low": str(bar.low),
                "close": str(bar.close),
                "volume": str(bar.volume),
                "regime": snap.regime.value,
                "cash_daily_return": str(snap.cash_daily_return),
            })
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    csv_feed = load_csv_market_feed(csv_path, instruments=raw_feed.instruments, warmup_days=60)
    cohort = generate_client_cohort(num_clients=6, seed=314)
    result = PortfolioSimulator(seed=314, num_clients=6, warmup_days=60, live_days=20).run(
        market_feed=csv_feed, cohort=cohort
    )
    assert result.newly_executed_violations == 0
    assert result.executed_unsuitable_trades == 0
    assert result.receipt_coverage == 1.0
    assert result.invariant_scan.passed
    assert result.total_monitoring_evaluations == 6 * 20

