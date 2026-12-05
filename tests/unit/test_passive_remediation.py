from decimal import Decimal

from src.engine.validator import Validator
from src.models import OrderBatch
from src.models import Holding, Order, OrderBatch, OrderSide, PortfolioState


def test_passive_breach_can_be_reduced_without_full_immediate_cure(client, policy, instruments, price_book):
    # 80% equity breaches the 60% asset-class and concentration caps.
    portfolio = PortfolioState(
        client_id=client.client_id, version=3, cash=Decimal("20000"),
        holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("800")),),
    )
    batch = OrderBatch(
        batch_id="REMEDY-1", client_id=client.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.SELL, quantity="100", reference_price="100"),),
    )
    receipt = Validator().validate(batch, client, policy, portfolio, instruments, price_book)
    assert receipt.approved
    assert receipt.violations == ()
    assert receipt.projected_holdings == (("EQ_LARGE", Decimal("700")),)
    assert receipt.unresolved_passive_breaches
    assert all(v.classification == "UNRESOLVED_PASSIVE" for v in receipt.unresolved_passive_breaches)
    assert {v.rule_id for v in receipt.unresolved_passive_breaches} == {"SINGLE_INSTRUMENT_CONCENTRATION", "ASSET_CLASS_BAND_MAX"}
    assert receipt.projected_cash > portfolio.cash


def test_passive_breach_must_not_be_worsened(client, policy, instruments, price_book):
    portfolio = PortfolioState(
        client_id=client.client_id, version=3, cash=Decimal("20000"),
        holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("800")),),
    )
    batch = OrderBatch(
        batch_id="WORSEN-1", client_id=client.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="10", reference_price="100"),),
    )
    receipt = Validator().validate(batch, client, policy, portfolio, instruments, price_book)
    assert not receipt.approved
    assert any(v.classification == "WORSENED" for v in receipt.violations)


def test_restricted_existing_holding_can_be_sold_to_reduce_breach(client, policy, instruments, price_book):
    from src.engine.ledger import Ledger
    from src.models import Holding, PortfolioState

    restricted_client = client.model_copy(update={"restricted_instrument_ids": frozenset({"EQ_LARGE"})})
    portfolio = PortfolioState(
        client_id=client.client_id, version=0, cash=Decimal("80000"),
        holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("200")),),
    )
    validator = Validator()
    receipt = validator.validate(OrderBatch(
        batch_id="SELL-RESTRICTED", client_id=client.client_id, base_portfolio_version=0,
        policy_version=policy.policy_version, price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.SELL, quantity="50", reference_price="100"),),
    ), restricted_client, policy, portfolio, instruments, price_book)
    assert receipt.approved
    assert receipt.unresolved_passive_breaches

    ledger = Ledger(validator=validator)
    ledger.open_account(
        restricted_client, initial_cash=Decimal("80000"),
        initial_holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("200")),),
    )
    updated = ledger.commit(
        OrderBatch(batch_id="SELL-RESTRICTED", client_id=client.client_id, base_portfolio_version=0,
                   policy_version=policy.policy_version, price_book_day=price_book.as_of_day,
                   orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.SELL, quantity="50", reference_price="100"),)),
        receipt, restricted_client, policy, instruments, price_book
    )
    assert updated.quantity_of("EQ_LARGE") == Decimal("150")


def test_partial_sell_of_unsuitable_risk_tier_holding_succeeds(client, policy, instruments, price_book):
    from src.engine.ledger import Ledger
    from src.models import ClientProfile, RiskProfile

    conservative = ClientProfile(
        client_id=client.client_id, risk_profile=RiskProfile.CONSERVATIVE,
        investment_horizon_years=5, initial_capital=Decimal("100000"),
        investment_goal="Capital preservation",
    )
    conservative_policy = policy.model_copy(update={"max_instrument_risk_tier": 2})
    # 100 shares of tier-5 RISKY_COM @ $50 = $5,000 (5% of $100k NAV, within commodity 20% cap).
    portfolio = PortfolioState(
        client_id=client.client_id, version=0, cash=Decimal("95000"),
        holdings=(Holding(instrument_id="RISKY_COM", quantity=Decimal("100")),),
    )
    validator = Validator()
    batch = OrderBatch(
        batch_id="SELL-UNSUITABLE-PARTIAL", client_id=client.client_id, base_portfolio_version=0,
        policy_version=conservative_policy.policy_version, price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="RISKY_COM", side=OrderSide.SELL, quantity="50", reference_price="50"),),
    )
    receipt = validator.validate(batch, conservative, conservative_policy, portfolio, instruments, price_book)
    assert receipt.approved
    assert receipt.violations == ()
    assert len(receipt.unresolved_passive_breaches) == 1
    breach = receipt.unresolved_passive_breaches[0]
    assert breach.rule_id == "UNSUITABLE_RISK_TIER_HOLDING"
    assert breach.classification == "UNRESOLVED_PASSIVE"
    assert breach.excess_amount == Decimal("50")
    assert "by 3" in breach.message

    ledger = Ledger(validator=validator)
    ledger.open_account(
        conservative, initial_cash=Decimal("95000"),
        initial_holdings=(Holding(instrument_id="RISKY_COM", quantity=Decimal("100")),),
    )
    updated = ledger.commit(batch, receipt, conservative, conservative_policy, instruments, price_book)
    assert updated.quantity_of("RISKY_COM") == Decimal("50")


def test_multi_breach_remediation_not_deadlocked_by_fee_nav_shrinkage(client, policy, instruments, price_book):
    from src.engine.ledger import Ledger
    from src.models import AssetClass, Instrument, LiquidityTier, PriceBook, PriceQuote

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
    # Cap at 35% per single instrument and 80% equity so both EQ_A (38%) and EQ_B (37%) breach concentration.
    tight_bands = tuple(
        b.model_copy(update={"maximum_weight": Decimal("0.80")}) if b.asset_class == AssetClass.EQUITY else b
        for b in policy.asset_class_bands
    )
    tight_policy = policy.model_copy(update={
        "max_single_instrument_weight": Decimal("0.35"),
        "asset_class_bands": tight_bands,
    })
    portfolio = PortfolioState(
        client_id=client.client_id, version=0, cash=Decimal("25000"),
        holdings=(
            Holding(instrument_id="EQ_A", quantity=Decimal("380")),
            Holding(instrument_id="EQ_B", quantity=Decimal("370")),
        ),
    )
    validator = Validator()
    # Sell 50 shares of EQ_A -> EQ_A drops to 33%, EQ_B is untouched (weight rises slightly above 37% due to fees).
    batch = OrderBatch(
        batch_id="REMEDY-A-ONLY", client_id=client.client_id, base_portfolio_version=0,
        policy_version=tight_policy.policy_version, price_book_day=multi_prices.as_of_day,
        orders=(Order(instrument_id="EQ_A", side=OrderSide.SELL, quantity="50", reference_price="100"),),
    )
    receipt = validator.validate(batch, client, tight_policy, portfolio, multi_instruments, multi_prices)
    assert receipt.approved
    assert receipt.violations == ()
    assert {v.instrument_id for v in receipt.unresolved_passive_breaches} == {"EQ_B"}
    assert receipt.unresolved_passive_breaches[0].actual > Decimal("0.37")

    ledger = Ledger(validator=validator)
    ledger.open_account(
        client, initial_cash=Decimal("25000"),
        initial_holdings=(
            Holding(instrument_id="EQ_A", quantity=Decimal("380")),
            Holding(instrument_id="EQ_B", quantity=Decimal("370")),
        ),
    )
    updated = ledger.commit(batch, receipt, client, tight_policy, multi_instruments, multi_prices)
    assert updated.quantity_of("EQ_A") == Decimal("330")
    assert updated.quantity_of("EQ_B") == Decimal("370")

    # Buying into the already-breaching untouched position EQ_B must still be rejected as WORSENED.
    worsen_b = OrderBatch(
        batch_id="WORSEN-B", client_id=client.client_id, base_portfolio_version=1,
        policy_version=tight_policy.policy_version, price_book_day=multi_prices.as_of_day,
        orders=(
            Order(instrument_id="EQ_A", side=OrderSide.SELL, quantity="50", reference_price="100"),
            Order(instrument_id="EQ_B", side=OrderSide.BUY, quantity="5", reference_price="100"),
        ),
    )
    bad_receipt = validator.validate(worsen_b, client, tight_policy, updated, multi_instruments, multi_prices)
    assert not bad_receipt.approved
    assert any(v.rule_id == "SINGLE_INSTRUMENT_CONCENTRATION" and v.classification == "WORSENED" for v in bad_receipt.violations)


def test_restricted_asset_class_partial_sell_not_blocked_by_nav_shrinkage(client, policy, instruments, price_book):
    from src.models import AssetClass

    restricted_client = client.model_copy(update={"restricted_asset_classes": frozenset({AssetClass.COMMODITY})})
    # Hold two restricted commodity units or one commodity + one equity, pay fees on another trade or partial sell.
    portfolio = PortfolioState(
        client_id=client.client_id, version=0, cash=Decimal("85000"),
        holdings=(
            Holding(instrument_id="RISKY_COM", quantity=Decimal("200")),  # $10,000
            Holding(instrument_id="EQ_LARGE", quantity=Decimal("50")),    # $5,000
        ),
    )
    # Use a policy that allows tier 5 (e.g. aggressive) so only RESTRICTED_ASSET_CLASS_HOLDING applies.
    from src.models import ClientProfile, RiskProfile
    agg_client = ClientProfile(
        client_id=client.client_id, risk_profile=RiskProfile.AGGRESSIVE,
        investment_horizon_years=10, initial_capital=Decimal("100000"),
        investment_goal="Growth", restricted_asset_classes=frozenset({AssetClass.COMMODITY}),
    )
    agg_policy = policy.model_copy(update={"max_instrument_risk_tier": 5, "restricted_asset_classes": frozenset({AssetClass.COMMODITY})})
    # Also test partial sell of RISKY_COM while selling EQ_LARGE with fees -> RISKY_COM quantity strictly drops.
    batch = OrderBatch(
        batch_id="SELL-RESTRICTED-CLASS", client_id=client.client_id, base_portfolio_version=0,
        policy_version=agg_policy.policy_version, price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="RISKY_COM", side=OrderSide.SELL, quantity="50", reference_price="50"),),
    )
    receipt = Validator().validate(batch, agg_client, agg_policy, portfolio, instruments, price_book)
    assert receipt.approved
    assert len(receipt.unresolved_passive_breaches) == 1
    assert receipt.unresolved_passive_breaches[0].rule_id == "RESTRICTED_ASSET_CLASS_HOLDING"
    assert receipt.unresolved_passive_breaches[0].excess_amount == Decimal("150")


def test_asset_class_band_max_multi_breach_not_deadlocked_by_fees(client, policy, instruments, price_book):
    # Both EQUITY (70% > 60% cap) and COMMODITY (15% > 10% cap) breach ASSET_CLASS_BAND_MAX.
    # Selling EQUITY incurs fees that raise COMMODITY's post-trade weight slightly above 15%; must still succeed.
    from src.models import AssetClass

    tight_bands = tuple(
        b.model_copy(update={"maximum_weight": Decimal("0.10")}) if b.asset_class == AssetClass.COMMODITY else b
        for b in policy.asset_class_bands
    )
    agg_client = client.model_copy(update={"risk_profile": "aggressive"})
    tight_policy = policy.model_copy(update={
        "max_instrument_risk_tier": 5,
        "max_single_instrument_weight": Decimal("0.80"),
        "asset_class_bands": tight_bands,
    })
    portfolio = PortfolioState(
        client_id=client.client_id, version=0, cash=Decimal("15000"),
        holdings=(
            Holding(instrument_id="EQ_LARGE", quantity=Decimal("700")),   # $70,000 = 70%
            Holding(instrument_id="RISKY_COM", quantity=Decimal("300")),  # $15,000 = 15%
        ),
    )
    batch = OrderBatch(
        batch_id="REMEDY-EQ-CLASS", client_id=client.client_id, base_portfolio_version=0,
        policy_version=tight_policy.policy_version, price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.SELL, quantity="150", reference_price="100"),),
    )
    receipt = Validator().validate(batch, agg_client, tight_policy, portfolio, instruments, price_book)
    assert receipt.approved
    assert {v.asset_class for v in receipt.unresolved_passive_breaches} == {"commodity"}
