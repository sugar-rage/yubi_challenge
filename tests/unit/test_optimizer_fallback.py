from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import numpy as np

from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine import allocation as allocation_mod
from src.engine.allocation import (
    AllocationStatus,
    PortfolioAllocationOptimizer,
    verify_allocation,
)
from src.engine.covariance import EWMACovarianceEngine
from src.engine.risk_envelope import build_risk_envelope
from src.models import AssetClass, AssetClassBand, ClientProfile, MarketRegime, RiskProfile


def test_forced_solver_failure_uses_verified_deterministic_fallback():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    view = feed.view(65)
    cov_est = EWMACovarianceEngine().estimate_from_market_view(view, window=60)
    client = ClientProfile(
        client_id="C-FB",
        risk_profile=RiskProfile.MODERATE,
        investment_horizon_years=8,
        initial_capital=Decimal("100000"),
        investment_goal="Balanced",
    )
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    # Pass infeasible/stale current weights (e.g., 80% in risky equity) -> fallback must NEVER return them.
    infeasible_prev = {"EQ_SC_ALPHA": 0.80}
    env = build_risk_envelope(
        client, policy, feed.instruments, infeasible_prev, view,
        current_volatility=0.18, current_drawdown=0.09, max_drawdown=0.09,
        regime=MarketRegime.CRASH,
    )
    opt = PortfolioAllocationOptimizer()
    res = opt.optimize(
        env, cov_est, view, feed.instruments, infeasible_prev,
        current_cash_weight=0.20, force_solver_failure=True,
    )
    assert res.status == AllocationStatus.FALLBACK_USED
    assert res.solver_fallback_count == 1
    assert not res.solver_success
    assert res.weights is not None and res.cash_weight is not None
    assert res.weights["EQ_SC_ALPHA"] == 0.0

    vec = np.array([res.weights[i.instrument_id] for i in feed.instruments] + [res.cash_weight])
    ok, failures = verify_allocation(vec, env, cov_est.covariance_matrix, feed.instruments)
    assert ok, failures


def test_corrupted_solver_output_is_rejected_and_falls_back(monkeypatch):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    view = feed.view(65)
    cov_est = EWMACovarianceEngine().estimate_from_market_view(view, window=60)
    client = ClientProfile(
        client_id="C-CORRUPT",
        risk_profile=RiskProfile.CONSERVATIVE,
        investment_horizon_years=5,
        initial_capital=Decimal("100000"),
        investment_goal="Preservation",
        restricted_instrument_ids=frozenset({"GOV_LONG"}),
    )
    policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    env = build_risk_envelope(
        client, policy, feed.instruments, {}, view,
        current_volatility=0.07, current_drawdown=0.0, max_drawdown=0.0,
    )

    n = len(feed.instruments)

    def fake_minimize(*args, **kwargs):
        # Pretend SLSQP succeeded while violating sum==1 and restricted GOV_LONG.
        bad_vec = np.zeros(n + 1, dtype=np.float64)
        gov_long_idx = [i.instrument_id for i in feed.instruments].index("GOV_LONG")
        bad_vec[gov_long_idx] = 0.90
        bad_vec[n] = 0.05
        return SimpleNamespace(success=True, message="fake success", x=bad_vec)

    monkeypatch.setattr(allocation_mod, "minimize", fake_minimize)
    res = PortfolioAllocationOptimizer().optimize(env, cov_est, view, feed.instruments, {})
    assert res.status == AllocationStatus.FALLBACK_USED
    assert res.solver_fallback_count == 1
    assert res.weights is not None and res.weights["GOV_LONG"] == 0.0
    vec = np.array([res.weights[i.instrument_id] for i in feed.instruments] + [res.cash_weight])
    ok, _ = verify_allocation(vec, env, cov_est.covariance_matrix, feed.instruments)
    assert ok


def test_infeasible_envelope_returns_no_feasible_allocation():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=60, live_days=10)).generate()
    view = feed.view(65)
    cov_est = EWMACovarianceEngine().estimate_from_market_view(view, window=60)
    client = ClientProfile(
        client_id="C-INF",
        risk_profile=RiskProfile.AGGRESSIVE,
        investment_horizon_years=10,
        initial_capital=Decimal("100000"),
        investment_goal="Growth",
        restricted_asset_classes=frozenset({AssetClass.GOLD}),
    )
    base_policy = build_default_policy(client, effective_date=date(2026, 12, 1))
    bad_bands = tuple(
        AssetClassBand(asset_class=AssetClass.GOLD, minimum_weight="0.10", maximum_weight="0.30")
        if b.asset_class == AssetClass.GOLD
        else b
        for b in base_policy.asset_class_bands
    )
    policy = base_policy.model_copy(update={"asset_class_bands": bad_bands})
    env = build_risk_envelope(client, policy, feed.instruments, {}, view, 0.12, 0.0, 0.0)
    assert not env.is_feasible

    res = PortfolioAllocationOptimizer().optimize(env, cov_est, view, feed.instruments, {})
    assert res.status == AllocationStatus.NO_FEASIBLE_ALLOCATION
    assert res.weights is None
    assert res.cash_weight is None
    assert res.diagnostics

