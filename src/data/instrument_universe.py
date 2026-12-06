from __future__ import annotations

from decimal import Decimal

from src.models.instrument import AssetClass, Instrument, LiquidityTier
from src.models.market import InstrumentSpec


def build_default_instrument_universe() -> tuple[InstrumentSpec, ...]:
    """Return the frozen 14-instrument diversified Stage 2 simulation universe.

    Cash is intentionally excluded from tradable instruments and represented
    through PortfolioState.cash per the frozen system architecture.
    """
    return (
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="EQ_LC_BROAD",
                name="Large-Cap Core Equity ETF",
                asset_class=AssetClass.EQUITY,
                sector="broad_market",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=3,
            ),
            starting_price=Decimal("100.00"),
            base_daily_volume=Decimal("4500000"),
            annual_expected_return=Decimal("0.090"),
            annual_volatility=Decimal("0.160"),
            description="Broad large-cap domestic equity core index exposure.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="EQ_LC_TECH",
                name="Large-Cap Technology Growth ETF",
                asset_class=AssetClass.EQUITY,
                sector="technology",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=4,
            ),
            starting_price=Decimal("150.00"),
            base_daily_volume=Decimal("3200000"),
            annual_expected_return=Decimal("0.115"),
            annual_volatility=Decimal("0.220"),
            description="Growth-oriented large-cap technology sector exposure.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="EQ_LC_DEF",
                name="Large-Cap Defensive Utilities & Staples ETF",
                asset_class=AssetClass.EQUITY,
                sector="defensive",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=2,
            ),
            starting_price=Decimal("85.00"),
            base_daily_volume=Decimal("1900000"),
            annual_expected_return=Decimal("0.068"),
            annual_volatility=Decimal("0.125"),
            description="Lower-beta defensive equity exposure suitable for conservative sleeves.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="EQ_MC_CORE",
                name="Mid-Cap Blend Equity ETF",
                asset_class=AssetClass.EQUITY,
                sector="mid_cap",
                liquidity_tier=LiquidityTier.MEDIUM,
                risk_tier=4,
            ),
            starting_price=Decimal("110.00"),
            base_daily_volume=Decimal("1250000"),
            annual_expected_return=Decimal("0.100"),
            annual_volatility=Decimal("0.195"),
            description="Diversified mid-cap equity growth and value exposure.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="EQ_SC_ALPHA",
                name="Small-Cap Cyclical Equity ETF",
                asset_class=AssetClass.EQUITY,
                sector="cyclicals",
                liquidity_tier=LiquidityTier.LOW,
                risk_tier=5,
            ),
            starting_price=Decimal("75.00"),
            base_daily_volume=Decimal("650000"),
            annual_expected_return=Decimal("0.120"),
            annual_volatility=Decimal("0.250"),
            description="Higher-beta small-cap cyclical equity exposure.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="GOV_SHORT",
                name="Short-Duration Treasury Bond ETF",
                asset_class=AssetClass.GOVERNMENT_BOND,
                sector="sovereign_short",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=1,
            ),
            starting_price=Decimal("100.00"),
            base_daily_volume=Decimal("5200000"),
            annual_expected_return=Decimal("0.038"),
            annual_volatility=Decimal("0.022"),
            description="1-3 year sovereign bills and notes with minimal duration risk.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="GOV_INTER",
                name="Intermediate Treasury Bond ETF",
                asset_class=AssetClass.GOVERNMENT_BOND,
                sector="sovereign_inter",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=1,
            ),
            starting_price=Decimal("100.00"),
            base_daily_volume=Decimal("3800000"),
            annual_expected_return=Decimal("0.044"),
            annual_volatility=Decimal("0.055"),
            description="5-7 year sovereign bond benchmark providing defensive ballast.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="GOV_LONG",
                name="Long-Duration Sovereign Bond ETF",
                asset_class=AssetClass.GOVERNMENT_BOND,
                sector="sovereign_long",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=2,
            ),
            starting_price=Decimal("100.00"),
            base_daily_volume=Decimal("2600000"),
            annual_expected_return=Decimal("0.050"),
            annual_volatility=Decimal("0.115"),
            description="15-20 year duration sovereign debt sensitive to interest-rate shocks.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="CORP_SHORT",
                name="Short-Duration Investment Grade Credit ETF",
                asset_class=AssetClass.CORPORATE_BOND,
                sector="credit_short",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=2,
            ),
            starting_price=Decimal("100.00"),
            base_daily_volume=Decimal("2100000"),
            annual_expected_return=Decimal("0.045"),
            annual_volatility=Decimal("0.032"),
            description="Short-duration high-grade corporate fixed income.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="CORP_IG",
                name="Investment-Grade Corporate Bond ETF",
                asset_class=AssetClass.CORPORATE_BOND,
                sector="credit_ig",
                liquidity_tier=LiquidityTier.MEDIUM,
                risk_tier=2,
            ),
            starting_price=Decimal("100.00"),
            base_daily_volume=Decimal("1800000"),
            annual_expected_return=Decimal("0.052"),
            annual_volatility=Decimal("0.068"),
            description="Broad investment-grade corporate credit index.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="CORP_HY",
                name="High-Yield Corporate Credit ETF",
                asset_class=AssetClass.CORPORATE_BOND,
                sector="credit_hy",
                liquidity_tier=LiquidityTier.LOW,
                risk_tier=4,
            ),
            starting_price=Decimal("95.00"),
            base_daily_volume=Decimal("900000"),
            annual_expected_return=Decimal("0.070"),
            annual_volatility=Decimal("0.120"),
            description="Sub-investment-grade corporate bonds with equity-linked spread risk.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="GOLD_PHYS",
                name="Physical Gold Bullion ETF",
                asset_class=AssetClass.GOLD,
                sector="precious_metals",
                liquidity_tier=LiquidityTier.HIGH,
                risk_tier=3,
            ),
            starting_price=Decimal("180.00"),
            base_daily_volume=Decimal("2400000"),
            annual_expected_return=Decimal("0.055"),
            annual_volatility=Decimal("0.145"),
            description="Physical gold bullion hedge against inflation and crisis tail risk.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="COMM_BROAD",
                name="Broad Diversified Commodity Basket ETF",
                asset_class=AssetClass.COMMODITY,
                sector="broad_commodity",
                liquidity_tier=LiquidityTier.MEDIUM,
                risk_tier=4,
            ),
            starting_price=Decimal("60.00"),
            base_daily_volume=Decimal("1100000"),
            annual_expected_return=Decimal("0.060"),
            annual_volatility=Decimal("0.175"),
            description="Diversified futures-backed agriculture, metals, and energy basket.",
        ),
        InstrumentSpec(
            instrument=Instrument(
                instrument_id="COMM_ENERGY",
                name="Energy & Industrial Metals Commodity ETF",
                asset_class=AssetClass.COMMODITY,
                sector="energy_metals",
                liquidity_tier=LiquidityTier.LOW,
                risk_tier=5,
            ),
            starting_price=Decimal("55.00"),
            base_daily_volume=Decimal("750000"),
            annual_expected_return=Decimal("0.072"),
            annual_volatility=Decimal("0.240"),
            description="Cyclical energy and industrial metals exposure with inflation sensitivity.",
        ),
    )


def default_instruments() -> tuple[Instrument, ...]:
    """Return Stage 1 Instrument objects for the default universe."""
    return tuple(spec.instrument for spec in build_default_instrument_universe())

