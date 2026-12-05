from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.engine.validator import Validator
from src.models import Order, OrderBatch, OrderSide


def make_batch(portfolio, policy, price_book, orders, batch_id="B001"):
    return OrderBatch(
        batch_id=batch_id, client_id=portfolio.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day, orders=tuple(orders),
    )


def test_valid_buy_is_approved(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="20", reference_price="100")
    ])
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert receipt.approved
    assert receipt.projected_cash < portfolio.cash
    assert receipt.projected_nav == receipt.pre_trade_nav - receipt.estimated_costs.total_cost
    assert len(receipt.digest) == 64


def test_restricted_risk_tier_is_rejected(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="RISKY_COM", side="buy", quantity="20", reference_price="50")
    ])
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert "UNSUITABLE_INSTRUMENT" in {v.rule_id for v in receipt.violations}


def test_halted_instrument_is_rejected(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="HALTED_EQ", side="buy", quantity="20", reference_price="100")
    ])
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert "INSTRUMENT_NOT_TRADEABLE" in {v.rule_id for v in receipt.violations}


def test_asset_class_max_band_is_enforced(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    # 700 shares × ₹100 would put equity above the 60% class cap.
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side="buy", quantity="700", reference_price="100")
    ])
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert any(v.rule_id == "ASSET_CLASS_BAND_MAX" and v.classification == "NEW" for v in receipt.violations)


def test_minimum_trade_notional_is_enforced(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side="buy", quantity="0.01", reference_price="100")
    ])
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert "MINIMUM_TRADE_NOTIONAL" in {v.rule_id for v in receipt.violations}


def test_mixed_sides_for_same_instrument_rejected_by_order_batch(client, policy, portfolio, instruments, price_book):
    with pytest.raises(ValidationError, match="Duplicate instrument_id"):
        make_batch(portfolio, policy, price_book, [
            Order(instrument_id="EQ_LARGE", side="buy", quantity="20", reference_price="100"),
            Order(instrument_id="EQ_LARGE", side="sell", quantity="1", reference_price="100"),
        ])


def test_duplicate_same_side_orders_rejected_by_order_batch(client, policy, portfolio, instruments, price_book):
    with pytest.raises(ValidationError, match="Duplicate instrument_id"):
        make_batch(portfolio, policy, price_book, [
            Order(instrument_id="EQ_LARGE", side="buy", quantity="10", reference_price="100"),
            Order(instrument_id="EQ_LARGE", side="buy", quantity="10", reference_price="100"),
        ])


def test_validator_defense_in_depth_rejects_unvalidated_duplicate_orders(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    mixed_batch = OrderBatch.model_construct(
        batch_id="B-MIXED", client_id=portfolio.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(
            Order(instrument_id="EQ_LARGE", side="buy", quantity="20", reference_price="100"),
            Order(instrument_id="EQ_LARGE", side="sell", quantity="1", reference_price="100"),
        ),
    )
    mixed_receipt = validator.validate(mixed_batch, client, policy, portfolio, instruments, price_book)
    assert not mixed_receipt.approved
    assert "CONFLICTING_ORDER_SIDES" in {v.rule_id for v in mixed_receipt.violations}

    same_side_batch = OrderBatch.model_construct(
        batch_id="B-SPLIT", client_id=portfolio.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(
            Order(instrument_id="EQ_LARGE", side="buy", quantity="10", reference_price="100"),
            Order(instrument_id="EQ_LARGE", side="buy", quantity="10", reference_price="100"),
        ),
    )
    split_receipt = validator.validate(same_side_batch, client, policy, portfolio, instruments, price_book)
    assert not split_receipt.approved
    assert "DUPLICATE_ORDER_INSTRUMENT" in {v.rule_id for v in split_receipt.violations}


def test_stale_version_is_rejected(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side="buy", quantity="20", reference_price="100")
    ])
    stale = batch.model_copy(update={"base_portfolio_version": 99})
    receipt = validator.validate(stale, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert "STALE_PORTFOLIO_VERSION" in {v.rule_id for v in receipt.violations}


def test_asset_class_band_checks_cash_floor(client, policy, portfolio, instruments, price_book):
    validator = Validator()
    # Buying 961 shares leaves positive but insufficient cash after costs, violating the 2% cash floor.
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side="buy", quantity="961", reference_price="100")
    ])
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert any(v.rule_id == "MIN_CASH_WEIGHT" and v.classification == "NEW" for v in receipt.violations)


def test_policy_cannot_override_conservative_client_suitability(policy, portfolio, instruments, price_book):
    from src.models import ClientProfile, RiskProfile

    conservative = ClientProfile(
        client_id="C001", risk_profile=RiskProfile.CONSERVATIVE,
        investment_horizon_years=4, initial_capital="100000", investment_goal="Capital preservation",
    )
    batch = make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side="buy", quantity="20", reference_price="100")
    ])
    receipt = Validator().validate(batch, conservative, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert "POLICY_EXCEEDS_CLIENT_SUITABILITY" in {v.rule_id for v in receipt.violations}
