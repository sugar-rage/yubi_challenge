import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.covariance import (
    EWMACovarianceEngine,
    FROZEN_EWMA_LAMBDA,
    FROZEN_SHRINKAGE_ALPHA,
    InsufficientHistoryError,
)


def test_ewma_and_diagonal_shrinkage_matches_hand_calculation():
    engine = EWMACovarianceEngine()
    assert engine.ewma_lambda == FROZEN_EWMA_LAMBDA == 0.94
    assert engine.shrinkage_alpha == FROZEN_SHRINKAGE_ALPHA == 0.10

    r = np.array([
        [0.01, -0.02],
        [0.03, 0.01],
        [-0.02, 0.04],
    ], dtype=np.float64)
    lam = 0.94
    alpha = 0.10

    # Default initialization: Sigma_0 = r_0 r_0^T, then recurse for t=1, 2.
    s0 = np.outer(r[0], r[0])
    s1 = lam * s0 + (1.0 - lam) * np.outer(r[1], r[1])
    s2 = lam * s1 + (1.0 - lam) * np.outer(r[2], r[2])
    expected_reg = (1.0 - alpha) * s2 + alpha * np.diag(np.diag(s2))

    est = engine.estimate(r, ("A", "B"))
    assert est.estimation_window == 3
    assert np.allclose(est.raw_ewma_matrix, s2, atol=1e-12)
    assert np.allclose(est.covariance_matrix, expected_reg, atol=1e-12)

    # Also verify explicit initial_cov path.
    init = np.array([[0.0004, 0.0001], [0.0001, 0.0009]], dtype=np.float64)
    step = lam * init + (1.0 - lam) * np.outer(r[0], r[0])
    step = lam * step + (1.0 - lam) * np.outer(r[1], r[1])
    est_init = engine.estimate(r[:2], ("A", "B"), initial_cov=init)
    assert np.allclose(est_init.raw_ewma_matrix, step, atol=1e-12)


def test_covariance_handles_zero_volatility_and_collinear_instruments():
    engine = EWMACovarianceEngine(regularization_epsilon=1e-8)
    # Asset Z has identically zero returns; Asset B = 2 * Asset A (rank deficient without shrinkage/jitter).
    a = np.array([0.01, -0.02, 0.015, -0.005, 0.02])
    returns = np.column_stack([a, 2.0 * a, np.zeros_like(a)])

    est = engine.estimate(returns, ("A", "B", "Z"))
    cov = est.covariance_matrix
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T, atol=1e-12)
    # Positive definite check via Cholesky
    np.linalg.cholesky(cov)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)
    assert est.volatilities[2] > 0.0
    assert np.allclose(np.diag(est.correlation_matrix), 1.0, atol=1e-12)
    assert est.regularization_applied >= 0.0


def test_covariance_rejects_insufficient_history_and_nonfinite_inputs():
    engine = EWMACovarianceEngine(min_observations=5)
    with pytest.raises(InsufficientHistoryError):
        engine.estimate(np.zeros((4, 2)), ("A", "B"))

    bad = np.array([[0.01, np.nan], [0.02, 0.01], [0.0, 0.0], [0.01, 0.02], [-0.01, 0.01]])
    with pytest.raises(ValueError, match="NaN|infinite"):
        engine.estimate(bad, ("A", "B"))


def test_covariance_from_market_view_respects_temporal_cutoff():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=33, warmup_days=60, live_days=30)).generate()
    engine = EWMACovarianceEngine()
    est = engine.estimate_from_market_view(feed.view(60), window=60)
    assert est.estimation_window == 60
    assert est.covariance_matrix.shape == (len(feed.instruments), len(feed.instruments))
    np.linalg.cholesky(est.covariance_matrix)


@given(
    rows=st.integers(min_value=5, max_value=40),
    cols=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=10000),
)
@settings(max_examples=25, deadline=None)
def test_covariance_properties_hold_on_arbitrary_finite_returns(rows, cols, seed):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.02, size=(rows, cols))
    ids = tuple(f"INST_{i}" for i in range(cols))
    est = EWMACovarianceEngine().estimate(returns, ids)
    cov = est.covariance_matrix
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)
    assert np.allclose(np.diag(est.correlation_matrix), 1.0, atol=1e-12)

