from decimal import Decimal

import numpy as np
import pytest

from src.data.generator import (
    MarketSimulationConfig,
    SyntheticMarketGenerator,
    default_regime_parameters,
    validate_correlation_matrix,
)
from src.data.instrument_universe import build_default_instrument_universe
from src.models import AssetClass, MarketRegime


def test_instrument_universe_meets_frozen_scope():
    specs = build_default_instrument_universe()
    assert 12 <= len(specs) <= 15
    ids = [s.instrument_id for s in specs]
    assert len(ids) == len(set(ids))
    classes = {s.instrument.asset_class for s in specs}
    assert {
        AssetClass.EQUITY,
        AssetClass.GOVERNMENT_BOND,
        AssetClass.CORPORATE_BOND,
        AssetClass.GOLD,
        AssetClass.COMMODITY,
    }.issubset(classes)
    assert AssetClass.CASH not in classes


def test_synthetic_generator_produces_560_valid_bars():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=123)).generate()
    assert feed.warmup_days == 60
    assert feed.live_start_day == 60
    assert feed.total_days == 560
    snaps = feed.all_snapshots()
    assert len(snaps) == 560

    for day, snap in enumerate(snaps):
        assert snap.trading_day == day
        for bar in snap.bars:
            assert bar.open > Decimal("0")
            assert bar.high > Decimal("0")
            assert bar.low > Decimal("0")
            assert bar.close > Decimal("0")
            assert bar.volume >= Decimal("0")
            assert bar.low <= bar.open <= bar.high
            assert bar.low <= bar.close <= bar.high
            assert bar.open.is_finite() and bar.close.is_finite()


def test_seed_determinism():
    feed_a = SyntheticMarketGenerator(MarketSimulationConfig(seed=999)).generate()
    feed_b = SyntheticMarketGenerator(MarketSimulationConfig(seed=999)).generate()
    feed_c = SyntheticMarketGenerator(MarketSimulationConfig(seed=1000)).generate()

    assert feed_a.all_snapshots() == feed_b.all_snapshots()
    assert feed_a.all_snapshots() != feed_c.all_snapshots()


def test_prefix_invariance_100_days_vs_560_days():
    feed_100 = SyntheticMarketGenerator(
        MarketSimulationConfig(seed=2026, warmup_days=60, live_days=40)
    ).generate()
    feed_560 = SyntheticMarketGenerator(
        MarketSimulationConfig(seed=2026, warmup_days=60, live_days=500)
    ).generate()

    assert feed_100.total_days == 100
    assert feed_560.total_days == 560
    assert feed_100.all_snapshots() == feed_560.all_snapshots()[:100]


def test_three_regimes_appear_in_scripted_stress_scenario():
    schedule = {
        **{d: MarketRegime.NORMAL for d in range(0, 30)},
        **{d: MarketRegime.RATE_SHOCK for d in range(30, 50)},
        **{d: MarketRegime.CRASH for d in range(50, 75)},
    }
    feed = SyntheticMarketGenerator(
        MarketSimulationConfig(seed=77, warmup_days=20, live_days=55, regime_schedule=schedule)
    ).generate()
    regimes = {snap.regime for snap in feed.all_snapshots()}
    assert regimes == {MarketRegime.NORMAL, MarketRegime.RATE_SHOCK, MarketRegime.CRASH}

    # Verify regime-dependent volatility scaling in Crash vs Normal using views.
    view = feed.view(74)
    rets = view.history_log_returns()
    normal_vol = float(np.std(rets[:29, 0]))
    crash_vol = float(np.std(rets[50:74, 0]))
    assert crash_vol > normal_vol


def test_correlation_matrices_validated_and_invalid_rejected():
    specs = build_default_instrument_universe()
    params = default_regime_parameters(specs)
    for regime, rp in params.items():
        chol = validate_correlation_matrix(rp.correlation_matrix)
        assert np.allclose(chol @ chol.T, rp.correlation_matrix, atol=1e-8)

    bad_non_pd = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    with pytest.raises(ValueError, match="positive definite"):
        validate_correlation_matrix(bad_non_pd)

    bad_asym = np.array([[1.0, 0.2], [0.1, 1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        validate_correlation_matrix(bad_asym)

