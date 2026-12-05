from datetime import date
from decimal import Decimal

import pytest

from src.models import (
    AssetClass, AssetClassBand, ClientProfile, Instrument, InstrumentStatus,
    LiquidityTier, PolicyConstraints, PriceBook, PriceQuote, RiskProfile,
)


@pytest.fixture
def client():
    return ClientProfile(
        client_id="C001", risk_profile=RiskProfile.MODERATE,
        investment_horizon_years=8, initial_capital=Decimal("100000.00"),
        investment_goal="Long-term wealth creation",
    )


@pytest.fixture
def instruments():
    return (
        Instrument(instrument_id="EQ_LARGE", name="Large Cap Equity ETF", asset_class=AssetClass.EQUITY,
                   sector="broad_market", liquidity_tier=LiquidityTier.HIGH, risk_tier=3),
        Instrument(instrument_id="GOVT_BOND", name="Government Bond ETF", asset_class=AssetClass.GOVERNMENT_BOND,
                   sector="sovereign", liquidity_tier=LiquidityTier.HIGH, risk_tier=1),
        Instrument(instrument_id="RISKY_COM", name="High Risk Commodity ETF", asset_class=AssetClass.COMMODITY,
                   sector="commodity", liquidity_tier=LiquidityTier.LOW, risk_tier=5),
        Instrument(instrument_id="HALTED_EQ", name="Halted Equity ETF", asset_class=AssetClass.EQUITY,
                   sector="broad_market", liquidity_tier=LiquidityTier.MEDIUM, risk_tier=3,
                   status=InstrumentStatus.HALTED),
    )


@pytest.fixture
def policy(client):
    bands = (
        AssetClassBand(asset_class=AssetClass.EQUITY, minimum_weight="0", maximum_weight="0.60"),
        AssetClassBand(asset_class=AssetClass.GOVERNMENT_BOND, minimum_weight="0", maximum_weight="0.80"),
        AssetClassBand(asset_class=AssetClass.CORPORATE_BOND, minimum_weight="0", maximum_weight="0.50"),
        AssetClassBand(asset_class=AssetClass.GOLD, minimum_weight="0", maximum_weight="0.30"),
        AssetClassBand(asset_class=AssetClass.COMMODITY, minimum_weight="0", maximum_weight="0.20"),
        AssetClassBand(asset_class=AssetClass.CASH, minimum_weight="0.02", maximum_weight="1.00"),
    )
    return PolicyConstraints(
        client_id=client.client_id, policy_version="p-v1", effective_date=date(2026, 12, 1),
        max_instrument_risk_tier=4, max_single_instrument_weight=Decimal("0.60"),
        min_cash_weight=Decimal("0.02"), min_liquid_weight=Decimal("0.10"),
        max_turnover_weight=Decimal("0.50"), minimum_trade_notional=Decimal("10"),
        asset_class_bands=bands,
    )


@pytest.fixture
def portfolio(client):
    from src.models import PortfolioState
    return PortfolioState(client_id=client.client_id, version=0, cash=client.initial_capital, holdings=())


@pytest.fixture
def price_book():
    return PriceBook(as_of_day=0, quotes=(
        PriceQuote(instrument_id="EQ_LARGE", price=Decimal("100"), as_of_day=0),
        PriceQuote(instrument_id="GOVT_BOND", price=Decimal("100"), as_of_day=0),
        PriceQuote(instrument_id="RISKY_COM", price=Decimal("50"), as_of_day=0),
        PriceQuote(instrument_id="HALTED_EQ", price=Decimal("100"), as_of_day=0),
    ))
