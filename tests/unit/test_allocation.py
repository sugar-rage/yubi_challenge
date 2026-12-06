from datetime import date
from decimal import Decimal

import numpy as np

from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.allocation import (
    AllocationOptimizerConfig,
    AllocationStatus,
    PortfolioAllocationOptimizer,
    verify_allocation,
)
from src.engine.covariance import EWMACovarianceEngine, TRADING_DAYS_PER_YEAR
from src.engine.risk_envelope import build_risk_envelope
from src.models import ClientProfile, MarketRegime, RiskProfile


def _client(profile: RiskProfile) -> ClientProfile:
    return ClientProfile(
        client_id=f"C-{profile.value}",
        risk_profile=profile,
        investment_horizon_years=10,
        initial_capital=Decimal("100000"),
        investment_goal="Portfolio growth",
    )


def test_slsqp_analytical_gradient_matches_finite_difference():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=51, warmup_days=60, live_days=10)).generate()
    view = feed.view(60)
    cov_est = EWMACovarianceEngine().estimate_from_market_view(view, window=60)
    n = len(feed.instruments)
    sigma_full = np.zeros((n + 1, n + 1), dtype=np.float64)
    sigma_full[:n, :n] = cov_est.covariance_matrix
    rng = np.random.default_rng(9)
    mu_full = rng.normal(0.0002, 0.0003, size=n + 1)
    x_prev = np.full(n + 1, 1.0 / (n + 1))
    x = rng.dirichlet(np.ones(n + 1))
    gamma_c = 0.75
    lam_tc = 0.05

    def obj(v):
        return 0.5 * float(v @ sigma_full @ v) - gamma_c * float(mu_full @ v) + lam_tc * float(np.sum((v - x_prev) ** 2))

    analytic_grad = sigma_full @ x - gamma_c * mu_full + 2.0 * lam_tc * (x - x_prev)
    eps = 1e-7
    fd_grad = np.zeros_like(x)
    for i in range(n + 1):
        xp = x.copy()
        xm = x.copy()
        xp[i] += eps
        xm[i] -= eps
        fd_grad[i] = (obj(xp) - obj(xm)) / (2.0 * eps)

    assert np.allclose(analytic_grad, fd_grad, atol=1e-7)


def test_optimizer_produces_feasible_verified_allocations_across_profiles():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=20)).generate()
    view = feed.view(65)
    cov_est = EWMACovarianceEngine().estimate_from_market_view(view, window=60)
    optimizer = PortfolioAllocationOptimizer()

    vols_by_profile = {}
    for profile in (RiskProfile.CONSERVATIVE, RiskProfile.MODERATE, RiskProfile.AGGRESSIVE):
        c = _client(profile)
        policy = build_default_policy(c, effective_date=date(2026, 12, 1))
        env = build_risk_envelope(
            c, policy, feed.instruments, {}, view,
            current_volatility=0.10, current_drawdown=0.0, max_drawdown=0.0,
            regime=MarketRegime.NORMAL,
        )
        res = optimizer.optimize(env, cov_est, view, feed.instruments, {})
        assert res.status == AllocationStatus.OPTIMAL
        assert res.solver_success
        assert res.solver_fallback_count == 0
        assert res.weights is not None and res.cash_weight is not None

        vec = np.array([res.weights[i.instrument_id] for i in feed.instruments] + [res.cash_weight])
        ok, failures = verify_allocation(vec, env, cov_est.covariance_matrix, feed.instruments)
        assert ok, f"Verification failed for {profile}: {failures}"
        assert abs(sum(res.weights.values()) + res.cash_weight - 1.0) <= 1e-6
        assert res.cash_weight >= env.min_cash_weight - 1e-6
        vols_by_profile[profile] = res.expected_annual_volatility

        # Reproducibility check
        res2 = optimizer.optimize(env, cov_est, view, feed.instruments, {})
        assert res == res2

    assert vols_by_profile[RiskProfile.CONSERVATIVE] <= vols_by_profile[RiskProfile.AGGRESSIVE] + 1e-6


def test_turnover_penalty_reduces_trading_distance():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=19, warmup_days=60, live_days=20)).generate()
    view = feed.view(65)
    cov_est = EWMACovarianceEngine().estimate_from_market_view(view, window=60)
    c = _client(RiskProfile.MODERATE)
    policy = build_default_policy(c, effective_date=date(2026, 12, 1))
    current = {"EQ_LC_BROAD": 0.25, "GOV_INTER": 0.45}  # cash = 0.30
    env = build_risk_envelope(
        c, policy, feed.instruments, current, view,
        current_volatility=0.09, current_drawdown=0.0, max_drawdown=0.0,
    )

    low_tc = PortfolioAllocationOptimizer(AllocationOptimizerConfig(turnover_penalty=0.0))
    high_tc = PortfolioAllocationOptimizer(AllocationOptimizerConfig(turnover_penalty=2.0))
    res_low = low_tc.optimize(env, cov_est, view, feed.instruments, current, current_cash_weight=0.30)
    res_high = high_tc.optimize(env, cov_est, view, feed.instruments, current, current_cash_weight=0.30)

    def l2_dist(result):
        diffs = [(result.weights[iid] - current.get(iid, 0.0)) ** 2 for iid in env.instrument_ids]
        diffs.append((result.cash_weight - 0.30) ** 2)
        return float(np.sqrt(sum(diffs)))

    assert l2_dist(res_high) <= l2_dist(res_low) + 1e-6


def test_look_ahead_isolation_of_quant_pipeline():
    feed_short = SyntheticMarketGenerator(MarketSimulationConfig(seed=777, warmup_days=60, live_days=10)).generate()
    feed_long = SyntheticMarketGenerator(MarketSimulationConfig(seed=777, warmup_days=60, live_days=500)).generate()

    view_short = feed_short.view(65)
    view_long = feed_long.view(65)

    cov_short = EWMACovarianceEngine().estimate_from_market_view(view_short, window=60)
    cov_long = EWMACovarianceEngine().estimate_from_market_view(view_long, window=60)
    assert np.array_equal(cov_short.covariance_matrix, cov_long.covariance_matrix)

    c = _client(RiskProfile.MODERATE)
    policy = build_default_policy(c, effective_date=date(2026, 12, 1))
    env_short = build_risk_envelope(c, policy, feed_short.instruments, {}, view_short, 0.09, 0.0, 0.0)
    env_long = build_risk_envelope(c, policy, feed_long.instruments, {}, view_long, 0.09, 0.0, 0.0)
    assert env_short == env_long

    opt = PortfolioAllocationOptimizer()
    res_short = opt.optimize(env_short, cov_short, view_short, feed_short.instruments, {})
    res_long = opt.optimize(env_long, cov_long, view_long, feed_long.instruments, {})
    assert res_short == res_long

