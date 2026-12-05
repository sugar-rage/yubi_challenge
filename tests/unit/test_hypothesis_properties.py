"""Optional Hypothesis properties; skipped cleanly when Hypothesis is unavailable."""
from datetime import date
from decimal import Decimal

import pytest

hypothesis = pytest.importorskip("hypothesis", reason="Install Hypothesis to run generated property tests")
from hypothesis import given, settings, strategies as st

from src.engine.validator import Validator
from src.models import (
    AssetClass,
    AssetClassBand,
    ClientProfile,
    Instrument,
    InstrumentStatus,
    LiquidityTier,
    Order,
    OrderBatch,
    OrderSide,
    PolicyConstraints,
    PortfolioState,
    PriceBook,
    PriceQuote,
    RiskProfile,
)


def _fresh_test_context():
    client = ClientProfile(
        client_id="C001",
        risk_profile=RiskProfile.MODERATE,
        investment_horizon_years=8,
        initial_capital=Decimal("100000.00"),
        investment_goal="Long-term wealth creation",
    )
    instruments = (
        Instrument(
            instrument_id="EQ_LARGE",
            name="Large Cap Equity ETF",
            asset_class=AssetClass.EQUITY,
            sector="broad_market",
            liquidity_tier=LiquidityTier.HIGH,
            risk_tier=3,
        ),
        Instrument(
            instrument_id="GOVT_BOND",
            name="Government Bond ETF",
            asset_class=AssetClass.GOVERNMENT_BOND,
            sector="sovereign",
            liquidity_tier=LiquidityTier.HIGH,
            risk_tier=1,
        ),
        Instrument(
            instrument_id="RISKY_COM",
            name="High Risk Commodity ETF",
            asset_class=AssetClass.COMMODITY,
            sector="commodity",
            liquidity_tier=LiquidityTier.LOW,
            risk_tier=5,
        ),
        Instrument(
            instrument_id="HALTED_EQ",
            name="Halted Equity ETF",
            asset_class=AssetClass.EQUITY,
            sector="broad_market",
            liquidity_tier=LiquidityTier.MEDIUM,
            risk_tier=3,
            status=InstrumentStatus.HALTED,
        ),
    )
    bands = (
        AssetClassBand(asset_class=AssetClass.EQUITY, minimum_weight="0", maximum_weight="0.60"),
        AssetClassBand(asset_class=AssetClass.GOVERNMENT_BOND, minimum_weight="0", maximum_weight="0.80"),
        AssetClassBand(asset_class=AssetClass.CORPORATE_BOND, minimum_weight="0", maximum_weight="0.50"),
        AssetClassBand(asset_class=AssetClass.GOLD, minimum_weight="0", maximum_weight="0.30"),
        AssetClassBand(asset_class=AssetClass.COMMODITY, minimum_weight="0", maximum_weight="0.20"),
        AssetClassBand(asset_class=AssetClass.CASH, minimum_weight="0.02", maximum_weight="1.00"),
    )
    policy = PolicyConstraints(
        client_id=client.client_id,
        policy_version="p-v1",
        effective_date=date(2026, 12, 1),
        max_instrument_risk_tier=4,
        max_single_instrument_weight=Decimal("0.60"),
        min_cash_weight=Decimal("0.02"),
        min_liquid_weight=Decimal("0.10"),
        max_turnover_weight=Decimal("0.50"),
        minimum_trade_notional=Decimal("10"),
        asset_class_bands=bands,
    )
    portfolio = PortfolioState(
        client_id=client.client_id,
        version=0,
        cash=client.initial_capital,
        holdings=(),
    )
    price_book = PriceBook(
        as_of_day=0,
        quotes=(
            PriceQuote(instrument_id="EQ_LARGE", price=Decimal("100"), as_of_day=0),
            PriceQuote(instrument_id="GOVT_BOND", price=Decimal("100"), as_of_day=0),
            PriceQuote(instrument_id="RISKY_COM", price=Decimal("50"), as_of_day=0),
            PriceQuote(instrument_id="HALTED_EQ", price=Decimal("100"), as_of_day=0),
        ),
    )
    return client, policy, portfolio, instruments, price_book


@given(quantity=st.decimals(min_value=Decimal("0.01"), max_value=Decimal("1500"), places=2, allow_nan=False, allow_infinity=False))
@settings(max_examples=80, deadline=None, derandomize=True)
def test_validator_never_approves_negative_cash_projection(quantity):
    client, policy, portfolio, instruments, price_book = _fresh_test_context()
    batch = OrderBatch(
        batch_id="HYPOTHESIS-BUY", client_id=client.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.BUY,
                      quantity=quantity, reference_price=Decimal("100")),),
    )
    receipt = Validator().validate(batch, client, policy, portfolio, instruments, price_book)
    if receipt.approved:
        assert receipt.projected_cash >= Decimal("0")
        assert receipt.projected_nav == receipt.pre_trade_nav - receipt.estimated_costs.total_cost
    else:
        assert receipt.violations
