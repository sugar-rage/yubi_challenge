from decimal import Decimal

import pytest

from src.engine.costs import ExecutionCostModel
from src.engine.ledger import Ledger, LedgerError
from src.engine.rules import unresolved_passive_violations
from src.engine.validator import Validator
from src.models import (
    AssetClass,
    EstimatedCosts,
    Holding,
    Instrument,
    LiquidityTier,
    Order,
    OrderBatch,
    OrderCost,
    OrderSide,
    PortfolioState,
    PriceBook,
    PriceQuote,
    Violation,
)


def _make_batch(portfolio, policy, price_book, orders, batch_id="B-HARDEN"):
    return OrderBatch(
        batch_id=batch_id,
        client_id=portfolio.client_id,
        base_portfolio_version=portfolio.version,
        policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=tuple(orders),
    )


def test_cost_model_rejects_zero_negative_and_nonfinite_nav(client, policy, portfolio, instruments, price_book):
    model = ExecutionCostModel()
    batch = _make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="10", reference_price="100"),
    ])
    instrument_map = {inst.instrument_id: inst for inst in instruments}

    for bad_nav in (Decimal("0"), Decimal("-100"), Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity")):
        with pytest.raises(ValueError):
            model.estimate(batch, instrument_map, bad_nav)


def test_validator_rejects_zero_and_negative_nav_via_model_construct(client, policy, instruments, price_book):
    validator = Validator()
    for bad_cash in (Decimal("0"), Decimal("-500"), Decimal("NaN"), Decimal("Infinity")):
        bad_portfolio = PortfolioState.model_construct(
            client_id=client.client_id,
            version=0,
            cash=bad_cash,
            holdings=(),
        )
        batch = _make_batch(bad_portfolio, policy, price_book, [
            Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="10", reference_price="100"),
        ])
        receipt = validator.validate(batch, client, policy, bad_portfolio, instruments, price_book)
        assert not receipt.approved
        assert receipt.estimated_costs.total_cost == Decimal("0")
        assert receipt.violations


def test_validator_rejects_nan_infinite_and_nonpositive_order_quantities_via_model_construct(
    client, policy, portfolio, instruments, price_book
):
    validator = Validator()
    for bad_qty in (Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), Decimal("0"), Decimal("-5")):
        bad_order = Order.model_construct(
            instrument_id="EQ_LARGE",
            side=OrderSide.BUY,
            quantity=bad_qty,
            reference_price=Decimal("100"),
        )
        bad_batch = OrderBatch.model_construct(
            batch_id="B-BAD-QTY",
            client_id=client.client_id,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            price_book_day=price_book.as_of_day,
            orders=(bad_order,),
        )
        receipt = validator.validate(bad_batch, client, policy, portfolio, instruments, price_book)
        assert not receipt.approved
        assert "INVALID_ORDER_QUANTITY" in {v.rule_id for v in receipt.violations}
        assert receipt.estimated_costs.items == ()


def test_validator_rejects_invalid_reference_prices_and_malformed_orders_via_model_construct(
    client, policy, portfolio, instruments, price_book
):
    validator = Validator()
    for bad_price in (Decimal("NaN"), Decimal("Infinity"), Decimal("0"), Decimal("-100")):
        bad_order = Order.model_construct(
            instrument_id="EQ_LARGE",
            side=OrderSide.BUY,
            quantity=Decimal("10"),
            reference_price=bad_price,
        )
        bad_batch = OrderBatch.model_construct(
            batch_id="B-BAD-PRICE",
            client_id=client.client_id,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            price_book_day=price_book.as_of_day,
            orders=(bad_order,),
        )
        receipt = validator.validate(bad_batch, client, policy, portfolio, instruments, price_book)
        assert not receipt.approved
        assert "INVALID_ORDER_PRICE" in {v.rule_id for v in receipt.violations}
        assert receipt.estimated_costs.items == ()

    blank_id_order = Order.model_construct(
        instrument_id="   ",
        side=OrderSide.BUY,
        quantity=Decimal("10"),
        reference_price=Decimal("100"),
    )
    blank_batch = OrderBatch.model_construct(
        batch_id="B-BLANK-ID",
        client_id=client.client_id,
        base_portfolio_version=portfolio.version,
        policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(blank_id_order,),
    )
    blank_receipt = validator.validate(blank_batch, client, policy, portfolio, instruments, price_book)
    assert not blank_receipt.approved
    assert "INVALID_ORDER_INSTRUMENT_ID" in {v.rule_id for v in blank_receipt.violations}

    bad_side_order = Order.model_construct(
        instrument_id="EQ_LARGE",
        side="short",
        quantity=Decimal("10"),
        reference_price=Decimal("100"),
    )
    bad_side_batch = OrderBatch.model_construct(
        batch_id="B-BAD-SIDE",
        client_id=client.client_id,
        base_portfolio_version=portfolio.version,
        policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(bad_side_order,),
    )
    side_receipt = validator.validate(bad_side_batch, client, policy, portfolio, instruments, price_book)
    assert not side_receipt.approved
    assert "INVALID_ORDER_SIDE" in {v.rule_id for v in side_receipt.violations}

    empty_batch = OrderBatch.model_construct(
        batch_id="B-EMPTY",
        client_id=client.client_id,
        base_portfolio_version=portfolio.version,
        policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(),
    )
    empty_receipt = validator.validate(empty_batch, client, policy, portfolio, instruments, price_book)
    assert not empty_receipt.approved
    assert "EMPTY_ORDER_BATCH" in {v.rule_id for v in empty_receipt.violations}


def test_unknown_instrument_and_missing_price_rejected_before_cost_estimation(
    client, policy, portfolio, instruments, price_book
):
    class RaisingCostModel(ExecutionCostModel):
        def estimate(self, batch, instruments_arg, nav):
            raise AssertionError("Cost estimation should not be called when pre-cost order validation fails")

    validator = Validator(cost_model=RaisingCostModel())
    unknown_batch = _make_batch(portfolio, policy, price_book, [
        Order(instrument_id="NO_SUCH_ASSET", side=OrderSide.BUY, quantity="10", reference_price="100"),
    ])
    receipt = validator.validate(unknown_batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert "UNKNOWN_INSTRUMENT" in {v.rule_id for v in receipt.violations}

    partial_prices = PriceBook(as_of_day=0, quotes=(
        PriceQuote(instrument_id="GOVT_BOND", price=Decimal("100"), as_of_day=0),
    ))
    unpriced_batch = _make_batch(portfolio, policy, partial_prices, [
        Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="10", reference_price="100"),
    ])
    receipt2 = validator.validate(unpriced_batch, client, policy, portfolio, instruments, partial_prices)
    assert not receipt2.approved
    assert "MISSING_MARKET_PRICE" in {v.rule_id for v in receipt2.violations}


def test_mismatched_cost_estimate_items_rejected_by_validator_and_ledger(
    client, policy, portfolio, instruments, price_book
):
    batch = _make_batch(portfolio, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="10", reference_price="100"),
    ])
    instrument_map = {inst.instrument_id: inst for inst in instruments}

    mismatched_variants = [
        OrderCost(instrument_id="GOVT_BOND", side="buy", quantity=Decimal("10"), notional=Decimal("1000"),
                  commission=Decimal("0.50"), spread=Decimal("0.50"), slippage=Decimal("0.30"), total_cost=Decimal("1.30")),
        OrderCost(instrument_id="EQ_LARGE", side="sell", quantity=Decimal("10"), notional=Decimal("1000"),
                  commission=Decimal("0.50"), spread=Decimal("0.50"), slippage=Decimal("0.30"), total_cost=Decimal("1.30")),
        OrderCost(instrument_id="EQ_LARGE", side="buy", quantity=Decimal("9"), notional=Decimal("1000"),
                  commission=Decimal("0.50"), spread=Decimal("0.50"), slippage=Decimal("0.30"), total_cost=Decimal("1.30")),
        OrderCost(instrument_id="EQ_LARGE", side="buy", quantity=Decimal("10"), notional=Decimal("900"),
                  commission=Decimal("0.50"), spread=Decimal("0.50"), slippage=Decimal("0.30"), total_cost=Decimal("1.30")),
    ]
    for bad_item in mismatched_variants:
        bad_costs = EstimatedCosts(items=(bad_item,), total_cost=bad_item.total_cost)

        class StubCostModel(ExecutionCostModel):
            def estimate(self, b, insts, nav):
                return bad_costs

        _, _, proj_violations = Validator._project_batch(batch, portfolio, bad_costs, instrument_map)
        assert any(v.rule_id == "COST_ESTIMATE_MISMATCH" for v in proj_violations)

        stub_validator = Validator(cost_model=StubCostModel())
        receipt = stub_validator.validate(batch, client, policy, portfolio, instruments, price_book)
        assert not receipt.approved
        assert "COST_ESTIMATE_MISMATCH" in {v.rule_id for v in receipt.violations}

        # Also verify Ledger rejects mismatched cost_model independently even against a valid receipt.
        real_validator = Validator()
        valid_receipt = real_validator.validate(batch, client, policy, portfolio, instruments, price_book)
        assert valid_receipt.approved
        ledger = Ledger(validator=real_validator, cost_model=StubCostModel())
        ledger.open_account(client)
        with pytest.raises(LedgerError, match="mismatch"):
            ledger.commit(batch, valid_receipt, client, policy, instruments, price_book)


def test_fee_induced_new_concentration_breach_rejected(client, policy, instruments, price_book):
    # EQ_LARGE starts compliant at 34.99% (34,990 / 100,000 <= 35% cap).
    # Buying 100 shares of GOVT_BOND (10,000) leaves EQ_LARGE untouched in shares,
    # but fees (~30) shrink new_nav to ~99,970, pushing EQ_LARGE to ~35.0005% > 35%.
    tight_policy = policy.model_copy(update={"max_single_instrument_weight": Decimal("0.35")})
    portfolio = PortfolioState(
        client_id=client.client_id,
        version=0,
        cash=Decimal("65010"),
        holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("349.9")),),
    )
    batch = _make_batch(portfolio, tight_policy, price_book, [
        Order(instrument_id="GOVT_BOND", side=OrderSide.BUY, quantity="100", reference_price="100"),
    ])
    receipt = Validator().validate(batch, client, tight_policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert any(
        v.rule_id == "SINGLE_INSTRUMENT_CONCENTRATION"
        and v.instrument_id == "EQ_LARGE"
        and v.classification == "EXECUTION_COST"
        for v in receipt.violations
    )


def test_fee_induced_new_asset_class_max_breach_rejected(client, policy, instruments, price_book):
    # EQUITY starts compliant at 59.99% (59,990 / 100,000 <= 60% cap).
    # Buying 100 shares of GOVT_BOND incurs fees (~30) that push EQUITY over 60%.
    relaxed_single_policy = policy.model_copy(update={"max_single_instrument_weight": Decimal("0.80")})
    portfolio = PortfolioState(
        client_id=client.client_id,
        version=0,
        cash=Decimal("40010"),
        holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("599.9")),),
    )
    batch = _make_batch(portfolio, relaxed_single_policy, price_book, [
        Order(instrument_id="GOVT_BOND", side=OrderSide.BUY, quantity="100", reference_price="100"),
    ])
    receipt = Validator().validate(batch, client, relaxed_single_policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert any(
        v.rule_id == "ASSET_CLASS_BAND_MAX"
        and v.asset_class == "equity"
        and v.classification == "EXECUTION_COST"
        for v in receipt.violations
    )


def test_existing_passive_breach_does_not_permit_new_fee_induced_breach(client, policy, instruments, price_book):
    # EQ_A is an existing passive concentration breach (38% > 35%).
    # EQ_B is currently compliant at 34.99% <= 35%.
    # Selling 200 shares of EQ_A ($20,000) incurs ~$100+ of fees, shrinking new_nav < 99,900
    # and pushing EQ_B above 35% (34,990 / ~99,898 = 35.025%).
    # The existence of EQ_A's passive breach must NOT allow EQ_B's new fee-induced breach!
    eq_a = Instrument(
        instrument_id="EQ_A", name="Equity A", asset_class=AssetClass.EQUITY,
        sector="tech", liquidity_tier=LiquidityTier.HIGH, risk_tier=3,
    )
    eq_b = Instrument(
        instrument_id="EQ_B", name="Equity B", asset_class=AssetClass.EQUITY,
        sector="finance", liquidity_tier=LiquidityTier.HIGH, risk_tier=3,
    )
    multi_instruments = instruments + (eq_a, eq_b)
    multi_prices = PriceBook(as_of_day=0, quotes=price_book.quotes + (
        PriceQuote(instrument_id="EQ_A", price=Decimal("100"), as_of_day=0),
        PriceQuote(instrument_id="EQ_B", price=Decimal("100"), as_of_day=0),
    ))
    tight_bands = tuple(
        b.model_copy(update={"maximum_weight": Decimal("0.80")}) if b.asset_class == AssetClass.EQUITY else b
        for b in policy.asset_class_bands
    )
    tight_policy = policy.model_copy(update={
        "max_single_instrument_weight": Decimal("0.35"),
        "asset_class_bands": tight_bands,
    })
    portfolio = PortfolioState(
        client_id=client.client_id,
        version=0,
        cash=Decimal("27010"),
        holdings=(
            Holding(instrument_id="EQ_A", quantity=Decimal("380")),
            Holding(instrument_id="EQ_B", quantity=Decimal("349.9")),
        ),
    )
    batch = _make_batch(portfolio, tight_policy, multi_prices, [
        Order(instrument_id="EQ_A", side=OrderSide.SELL, quantity="200", reference_price="100"),
    ])
    receipt = Validator().validate(batch, client, tight_policy, portfolio, multi_instruments, multi_prices)
    assert not receipt.approved
    assert receipt.unresolved_passive_breaches == ()
    assert any(
        v.rule_id == "SINGLE_INSTRUMENT_CONCENTRATION"
        and v.instrument_id == "EQ_B"
        and v.classification == "EXECUTION_COST"
        for v in receipt.violations
    )


def test_unresolved_passive_violations_never_reclassifies_new_breach():
    pre = (Violation(rule_id="MIN_CASH_WEIGHT", message="pre", actual=Decimal("0.01"), limit=Decimal("0.02"), excess_amount=Decimal("0.01")),)
    post = (Violation(rule_id="SINGLE_INSTRUMENT_CONCENTRATION", instrument_id="EQ_B", message="new", actual=Decimal("0.36"), limit=Decimal("0.35"), excess_amount=Decimal("0.01")),)
    with pytest.raises(ValueError, match="not a pre-existing passive breach"):
        unresolved_passive_violations(pre, post)


def test_ledger_rejects_invalid_model_construct_batch_independently(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    valid_batch = _make_batch(initial, policy, price_book, [
        Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="10", reference_price="100"),
    ])
    receipt = validator.validate(valid_batch, client, policy, initial, instruments, price_book)
    assert receipt.approved

    # Bypassing Order/OrderBatch with model_construct must fail in Ledger too.
    bad_batch = OrderBatch.model_construct(
        batch_id=valid_batch.batch_id,
        client_id=valid_batch.client_id,
        base_portfolio_version=valid_batch.base_portfolio_version,
        policy_version=valid_batch.policy_version,
        price_book_day=valid_batch.price_book_day,
        orders=(Order.model_construct(
            instrument_id="EQ_LARGE",
            side=OrderSide.BUY,
            quantity=Decimal("NaN"),
            reference_price=Decimal("100"),
        ),),
    )
    with pytest.raises(LedgerError, match="quantity must be finite and positive"):
        ledger.commit(bad_batch, receipt, client, policy, instruments, price_book)

