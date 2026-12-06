from datetime import date
from decimal import Decimal

from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.risk_envelope import build_risk_envelope
from src.models import (
    AssetClass,
    AssetClassBand,
    ClientProfile,
    MarketRegime,
    PolicyConstraints,
    RiskProfile,
)


def _make_client(profile: RiskProfile, **kwargs) -> ClientProfile:
    return ClientProfile(
        client_id=f"C-{profile.value}",
        risk_profile=profile,
        investment_horizon_years=10,
        initial_capital=Decimal("100000"),
        investment_goal="Long-term goal",
        **kwargs,
    )


def test_risk_envelope_differentiates_profiles_and_applies_stress_overrides():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=10, warmup_days=60, live_days=10)).generate()
    view = feed.view(60)
    instruments = feed.instruments

    cons = _make_client(RiskProfile.CONSERVATIVE)
    mod = _make_client(RiskProfile.MODERATE)
    agg = _make_client(RiskProfile.AGGRESSIVE)

    env_cons = build_risk_envelope(
        cons, build_default_policy(cons, effective_date=date(2026, 12, 1)),
        instruments, {}, view, current_volatility=0.07, current_drawdown=0.0, max_drawdown=0.01,
        regime=MarketRegime.NORMAL,
    )
    env_mod = build_risk_envelope(
        mod, build_default_policy(mod, effective_date=date(2026, 12, 1)),
        instruments, {}, view, current_volatility=0.10, current_drawdown=0.0, max_drawdown=0.02,
        regime=MarketRegime.NORMAL,
    )
    env_agg = build_risk_envelope(
        agg, build_default_policy(agg, effective_date=date(2026, 12, 1)),
        instruments, {}, view, current_volatility=0.15, current_drawdown=0.0, max_drawdown=0.03,
        regime=MarketRegime.NORMAL,
    )

    assert env_cons.is_feasible and env_mod.is_feasible and env_agg.is_feasible
    assert env_cons.asset_class_max_weights[AssetClass.EQUITY] < env_mod.asset_class_max_weights[AssetClass.EQUITY]
    assert env_mod.asset_class_max_weights[AssetClass.EQUITY] < env_agg.asset_class_max_weights[AssetClass.EQUITY]
    assert env_cons.portfolio_volatility_ceiling < env_mod.portfolio_volatility_ceiling < env_agg.portfolio_volatility_ceiling
    assert env_cons.min_cash_weight >= env_mod.min_cash_weight >= env_agg.min_cash_weight

    # Crash + drawdown + vol spike triggers traceable Level 2 overrides.
    stressed_mod = build_risk_envelope(
        mod, build_default_policy(mod, effective_date=date(2026, 12, 1)),
        instruments, {}, view, current_volatility=0.25, current_drawdown=0.14, max_drawdown=0.14,
        regime=MarketRegime.CRASH,
    )
    assert stressed_mod.is_feasible
    assert stressed_mod.asset_class_max_weights[AssetClass.EQUITY] < env_mod.asset_class_max_weights[AssetClass.EQUITY]
    assert stressed_mod.asset_class_min_weights[AssetClass.EQUITY] == 0.0
    assert stressed_mod.min_cash_weight > env_mod.min_cash_weight
    assert stressed_mod.portfolio_volatility_ceiling < env_mod.portfolio_volatility_ceiling
    assert len(stressed_mod.override_reasons) >= 4


def test_level1_restrictions_never_relaxed_by_level2_or_level3():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=10, warmup_days=60, live_days=5)).generate()
    view = feed.view(60)
    instruments = feed.instruments

    client = _make_client(
        RiskProfile.MODERATE,
        restricted_instrument_ids=frozenset({"EQ_LC_BROAD"}),
        restricted_asset_classes=frozenset({AssetClass.COMMODITY}),
    )
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    env = build_risk_envelope(
        client, policy, instruments, {}, view,
        current_volatility=0.09, current_drawdown=0.0, max_drawdown=0.0,
        regime=MarketRegime.NORMAL,
    )
    assert env.is_feasible
    assert env.max_instrument_weights["EQ_LC_BROAD"] == 0.0
    assert env.max_instrument_weights["COMM_BROAD"] == 0.0
    assert env.max_instrument_weights["COMM_ENERGY"] == 0.0
    assert env.asset_class_max_weights[AssetClass.COMMODITY] == 0.0
    # Unsuitable tier-5 equity is excluded for moderate (max tier 4).
    assert env.max_instrument_weights["EQ_SC_ALPHA"] == 0.0


def test_infeasible_level1_envelope_explicitly_reported_never_relaxed():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=10, warmup_days=60, live_days=5)).generate()
    view = feed.view(60)
    instruments = feed.instruments

    # Restrict COMMODITY while Level 1 PolicyConstraints requires minimum 15% COMMODITY.
    client = _make_client(RiskProfile.AGGRESSIVE, restricted_asset_classes=frozenset({AssetClass.COMMODITY}))
    base_policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    conflicting_bands = tuple(
        AssetClassBand(asset_class=AssetClass.COMMODITY, minimum_weight="0.15", maximum_weight="0.20")
        if b.asset_class == AssetClass.COMMODITY
        else b
        for b in base_policy.asset_class_bands
    )
    policy = base_policy.model_copy(update={"asset_class_bands": conflicting_bands})
    env = build_risk_envelope(
        client, policy, instruments, {}, view,
        current_volatility=0.10, current_drawdown=0.0, max_drawdown=0.0,
    )
    assert not env.is_feasible
    assert env.asset_class_max_weights[AssetClass.COMMODITY] == 0.0
    assert env.infeasibility_reasons

