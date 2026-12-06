from __future__ import annotations

from enum import StrEnum
from typing import Sequence

import numpy as np
from scipy.optimize import linprog, minimize

from src.engine.covariance import CovarianceEstimate, TRADING_DAYS_PER_YEAR
from src.engine.risk_envelope import RiskEnvelope
from src.models.client import RiskProfile
from src.models.common import FrozenModel
from src.models.instrument import AssetClass, Instrument, LiquidityTier
from src.models.market import MarketView


class AllocationStatus(StrEnum):
    OPTIMAL = "optimal"
    FALLBACK_USED = "fallback_used"
    NO_FEASIBLE_ALLOCATION = "no_feasible_allocation"


DEFAULT_RISK_AVERSION: dict[RiskProfile, float] = {
    # Larger gamma_c places greater weight on -gamma_c * mu^T w (more return-seeking).
    RiskProfile.CONSERVATIVE: 0.25,
    RiskProfile.MODERATE: 0.75,
    RiskProfile.AGGRESSIVE: 1.50,
}


class AllocationOptimizerConfig(FrozenModel):
    """Configuration for SLSQP allocation optimization and verification."""

    turnover_penalty: float = 0.05
    expected_return_shrinkage: float = 0.60
    ewma_return_decay: float = 0.94
    constraint_tolerance: float = 1e-6
    max_iter: int = 400
    ftol: float = 1e-10


class AllocationResult(FrozenModel):
    """Verified target portfolio weights or explicit infeasibility diagnostic."""

    status: AllocationStatus
    weights: dict[str, float] | None = None
    cash_weight: float | None = None
    expected_daily_return: float | None = None
    expected_annual_volatility: float | None = None
    objective_value: float | None = None
    solver_success: bool = False
    solver_message: str
    solver_fallback_count: int = 0
    diagnostics: tuple[str, ...] = ()


def estimate_shrunk_expected_returns(
    market_view: MarketView,
    instrument_ids: Sequence[str],
    *,
    shrinkage: float = 0.60,
    ewma_decay: float = 0.94,
    window: int | None = None,
) -> np.ndarray:
    """Compute regularized expected daily returns strictly from MarketView <= as_of_day.

    Uses EWMA historical mean returns shrunk toward the cross-sectional grand mean
    (James-Stein-style shrinkage) and clipped to plausible daily bounds so noisy
    sample extremes cannot dominate mean-variance optimization.
    """
    returns = market_view.history_simple_returns(instrument_ids, window=window)
    n = len(instrument_ids)
    if returns.shape[0] == 0:
        return np.zeros(n, dtype=np.float64)

    t_obs = returns.shape[0]
    weights = (ewma_decay ** np.arange(t_obs - 1, -1, -1, dtype=np.float64))
    weights /= np.sum(weights)
    ewma_mean = weights @ returns
    grand_mean = float(np.mean(ewma_mean))
    mu = (1.0 - shrinkage) * ewma_mean + shrinkage * grand_mean
    # Plausible daily return clip (~ +/- 30% annualized).
    return np.clip(mu, -0.30 / TRADING_DAYS_PER_YEAR, 0.30 / TRADING_DAYS_PER_YEAR)


def verify_allocation(
    x: np.ndarray,
    envelope: RiskEnvelope,
    cov_matrix: np.ndarray,
    instruments: Sequence[Instrument],
    *,
    tol: float = 1e-6,
) -> tuple[bool, tuple[str, ...]]:
    """Independently verify all weights, bounds, bands, liquidity, and volatility constraints."""
    failures: list[str] = []
    n = len(instruments)
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape != (n + 1,):
        return False, (f"Allocation vector shape {arr.shape} != expected ({n + 1},)",)
    if not np.all(np.isfinite(arr)):
        return False, ("Allocation contains NaN or infinite values",)

    w = arr[:n]
    cash_w = float(arr[n])

    total_w = float(np.sum(arr))
    if abs(total_w - 1.0) > tol:
        failures.append(f"Weights sum to {total_w:.8f}, expected 1.0 +/- {tol}")
    if np.any(arr < -tol):
        failures.append(f"Negative allocation weight detected (min={float(np.min(arr)):.8f})")

    for i, inst in enumerate(instruments):
        iid = inst.instrument_id
        lo = envelope.min_instrument_weights[iid]
        hi = envelope.max_instrument_weights[iid]
        if w[i] < lo - tol or w[i] > hi + tol:
            failures.append(f"Instrument {iid} weight {w[i]:.6f} outside [{lo:.6f}, {hi:.6f}]")

    if cash_w < envelope.min_cash_weight - tol or cash_w > envelope.max_cash_weight + tol:
        failures.append(
            f"Cash weight {cash_w:.6f} outside [{envelope.min_cash_weight:.6f}, {envelope.max_cash_weight:.6f}]"
        )

    for ac in AssetClass:
        if ac == AssetClass.CASH:
            ac_w = cash_w
        else:
            ac_w = float(sum(w[i] for i, inst in enumerate(instruments) if inst.asset_class == ac))
        lo = envelope.asset_class_min_weights[ac]
        hi = envelope.asset_class_max_weights[ac]
        if ac_w < lo - tol or ac_w > hi + tol:
            failures.append(f"Asset class {ac.value} weight {ac_w:.6f} outside [{lo:.6f}, {hi:.6f}]")

    high_liq_w = cash_w + float(
        sum(w[i] for i, inst in enumerate(instruments) if inst.liquidity_tier == LiquidityTier.HIGH)
    )
    if high_liq_w < envelope.min_liquid_weight - tol:
        failures.append(f"Liquid weight {high_liq_w:.6f} below minimum {envelope.min_liquid_weight:.6f}")

    daily_var = float(w @ cov_matrix @ w)
    if daily_var < -1e-12:
        failures.append(f"Negative portfolio variance {daily_var}")
    ann_vol = float(np.sqrt(max(0.0, daily_var)) * np.sqrt(TRADING_DAYS_PER_YEAR))
    if ann_vol > envelope.portfolio_volatility_ceiling + tol:
        failures.append(
            f"Annualized volatility {ann_vol:.6f} exceeds ceiling {envelope.portfolio_volatility_ceiling:.6f}"
        )

    return len(failures) == 0, tuple(failures)


def _clean_verified_vector(x: np.ndarray, envelope: RiskEnvelope, instruments: Sequence[Instrument]) -> np.ndarray:
    """Clip tiny numerical negative zero noise while preserving unit sum cleanly."""
    cleaned = np.asarray(x, dtype=np.float64).copy()
    cleaned[np.abs(cleaned) < 1e-12] = 0.0
    cleaned = np.maximum(cleaned, 0.0)
    s = float(np.sum(cleaned))
    if s > 0.0 and abs(s - 1.0) > 1e-12:
        # Adjust cash slack if within cash bounds, otherwise normalize.
        n = len(instruments)
        diff = 1.0 - s
        new_cash = cleaned[n] + diff
        if envelope.min_cash_weight <= new_cash <= envelope.max_cash_weight:
            cleaned[n] = new_cash
        else:
            cleaned /= s
    return cleaned


class PortfolioAllocationOptimizer:
    """Mean-variance + quadratic turnover SLSQP optimizer with verified deterministic fallback."""

    def __init__(
        self,
        config: AllocationOptimizerConfig | None = None,
        risk_aversion_by_profile: dict[RiskProfile, float] | None = None,
    ) -> None:
        self.config = config or AllocationOptimizerConfig()
        self.risk_aversion_by_profile = risk_aversion_by_profile or dict(DEFAULT_RISK_AVERSION)

    def _build_lp_anchor(
        self,
        envelope: RiskEnvelope,
        cov_matrix: np.ndarray,
        instruments: Sequence[Instrument],
        *,
        prefer_inverse_vol: bool = True,
    ) -> np.ndarray | None:
        """Deterministic linear-program anchor satisfying all linear envelope constraints."""
        n = len(instruments)
        bounds = [
            (envelope.min_instrument_weights[inst.instrument_id], envelope.max_instrument_weights[inst.instrument_id])
            for inst in instruments
        ] + [(envelope.min_cash_weight, envelope.max_cash_weight)]

        # Objective: either inverse-vol reward (negative cost for high inverse-vol weights) or min variance proxy.
        if prefer_inverse_vol:
            vols = np.sqrt(np.maximum(np.diag(cov_matrix), 1e-10))
            inv_vol = 1.0 / vols
            inv_vol /= np.sum(inv_vol)
            c = np.concatenate([-inv_vol, [0.0]])
        else:
            # Minimize risky variance proxy (encourages cash and lowest-variance instruments).
            c = np.concatenate([np.diag(cov_matrix), [0.0]])

        a_eq = np.ones((1, n + 1), dtype=np.float64)
        b_eq = np.array([1.0], dtype=np.float64)

        a_ub_rows: list[np.ndarray] = []
        b_ub_vals: list[float] = []

        for ac in AssetClass:
            row = np.zeros(n + 1, dtype=np.float64)
            if ac == AssetClass.CASH:
                row[n] = 1.0
            else:
                for i, inst in enumerate(instruments):
                    if inst.asset_class == ac:
                        row[i] = 1.0
            lo = envelope.asset_class_min_weights[ac]
            hi = envelope.asset_class_max_weights[ac]
            if hi < 1.0:
                a_ub_rows.append(row)
                b_ub_vals.append(hi)
            if lo > 0.0:
                a_ub_rows.append(-row)
                b_ub_vals.append(-lo)

        liq_row = np.zeros(n + 1, dtype=np.float64)
        liq_row[n] = 1.0
        for i, inst in enumerate(instruments):
            if inst.liquidity_tier == LiquidityTier.HIGH:
                liq_row[i] = 1.0
        a_ub_rows.append(-liq_row)
        b_ub_vals.append(-envelope.min_liquid_weight)

        res = linprog(
            c=c,
            A_ub=np.vstack(a_ub_rows) if a_ub_rows else None,
            b_ub=np.array(b_ub_vals, dtype=np.float64) if b_ub_vals else None,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if not res.success or res.x is None or not np.all(np.isfinite(res.x)):
            return None
        return np.asarray(res.x, dtype=np.float64)

    def _deterministic_feasible_fallback(
        self,
        envelope: RiskEnvelope,
        cov_matrix: np.ndarray,
        instruments: Sequence[Instrument],
    ) -> tuple[np.ndarray | None, tuple[str, ...]]:
        """Attempt deterministic feasible fallback anchors and verify all constraints."""
        n = len(instruments)
        tol = self.config.constraint_tolerance
        notes: list[str] = []

        anchor_inv = self._build_lp_anchor(envelope, cov_matrix, instruments, prefer_inverse_vol=True)
        anchor_low_risk = self._build_lp_anchor(envelope, cov_matrix, instruments, prefer_inverse_vol=False)

        candidates: list[np.ndarray] = []
        if anchor_inv is not None:
            candidates.append(anchor_inv)
            ok_inv, _ = verify_allocation(anchor_inv, envelope, cov_matrix, instruments, tol=tol)
            if ok_inv:
                return _clean_verified_vector(anchor_inv, envelope, instruments), ("Inverse-volatility LP fallback accepted",)

        if anchor_low_risk is not None:
            # Blend from inverse-vol toward low-risk anchor via deterministic binary search if needed.
            if anchor_inv is not None:
                for step in range(1, 21):
                    alpha = step / 20.0
                    blend = (1.0 - alpha) * anchor_inv + alpha * anchor_low_risk
                    ok_blend, _ = verify_allocation(blend, envelope, cov_matrix, instruments, tol=tol)
                    if ok_blend:
                        return _clean_verified_vector(blend, envelope, instruments), (
                            f"De-risked inverse-volatility blend (alpha={alpha:.2f}) accepted",
                        )
            candidates.append(anchor_low_risk)
            ok_low, low_failures = verify_allocation(anchor_low_risk, envelope, cov_matrix, instruments, tol=tol)
            if ok_low:
                return _clean_verified_vector(anchor_low_risk, envelope, instruments), ("Low-risk LP fallback accepted",)
            notes.extend(low_failures)
        else:
            notes.append("Deterministic LP feasibility anchor failed")

        # Pure minimum-variance SLSQP solve over the linear feasible anchor as final deterministic fallback.
        if candidates:
            x0 = candidates[0]
            sigma_full = np.zeros((n + 1, n + 1), dtype=np.float64)
            sigma_full[:n, :n] = cov_matrix
            bounds = [
                (envelope.min_instrument_weights[inst.instrument_id], envelope.max_instrument_weights[inst.instrument_id])
                for inst in instruments
            ] + [(envelope.min_cash_weight, envelope.max_cash_weight)]
            constraints = self._linear_constraints(envelope, instruments)
            res = minimize(
                fun=lambda x: (0.5 * float(x @ sigma_full @ x), sigma_full @ x),
                x0=x0,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": self.config.max_iter, "ftol": self.config.ftol},
            )
            if res.success and res.x is not None:
                ok_mv, mv_failures = verify_allocation(res.x, envelope, cov_matrix, instruments, tol=tol)
                if ok_mv:
                    return _clean_verified_vector(res.x, envelope, instruments), ("Minimum-variance fallback accepted",)
                notes.extend(mv_failures)

        return None, tuple(dict.fromkeys(notes))

    def _linear_constraints(
        self,
        envelope: RiskEnvelope,
        instruments: Sequence[Instrument],
    ) -> list[dict]:
        n = len(instruments)
        constraints: list[dict] = [
            {
                "type": "eq",
                "fun": lambda x: float(np.sum(x) - 1.0),
                "jac": lambda x: np.ones(n + 1, dtype=np.float64),
            }
        ]

        for ac in AssetClass:
            vec = np.zeros(n + 1, dtype=np.float64)
            if ac == AssetClass.CASH:
                vec[n] = 1.0
            else:
                for i, inst in enumerate(instruments):
                    if inst.asset_class == ac:
                        vec[i] = 1.0
            if np.sum(vec) == 0.0:
                continue
            lo = envelope.asset_class_min_weights[ac]
            hi = envelope.asset_class_max_weights[ac]
            if lo > 0.0:
                constraints.append({
                    "type": "ineq",
                    "fun": (lambda x, v=vec, bound=lo: float(v @ x - bound)),
                    "jac": (lambda x, v=vec: v),
                })
            if hi < 1.0:
                constraints.append({
                    "type": "ineq",
                    "fun": (lambda x, v=vec, bound=hi: float(bound - v @ x)),
                    "jac": (lambda x, v=vec: -v),
                })

        liq_vec = np.zeros(n + 1, dtype=np.float64)
        liq_vec[n] = 1.0
        for i, inst in enumerate(instruments):
            if inst.liquidity_tier == LiquidityTier.HIGH:
                liq_vec[i] = 1.0
        if envelope.min_liquid_weight > 0.0:
            constraints.append({
                "type": "ineq",
                "fun": (lambda x, v=liq_vec, bound=envelope.min_liquid_weight: float(v @ x - bound)),
                "jac": (lambda x, v=liq_vec: v),
            })

        return constraints

    def optimize(
        self,
        envelope: RiskEnvelope,
        covariance: CovarianceEstimate,
        market_view: MarketView,
        instruments: Sequence[Instrument],
        current_weights: dict[str, float],
        *,
        expected_returns: np.ndarray | None = None,
        current_cash_weight: float | None = None,
        force_solver_failure: bool = False,
    ) -> AllocationResult:
        """Optimize portfolio weights using SLSQP with analytical gradients and fallback."""
        inst_tuple = tuple(instruments)
        inst_ids = tuple(inst.instrument_id for inst in inst_tuple)
        n = len(inst_tuple)

        if not envelope.is_feasible:
            return AllocationResult(
                status=AllocationStatus.NO_FEASIBLE_ALLOCATION,
                solver_success=False,
                solver_message="RiskEnvelope is infeasible",
                solver_fallback_count=0,
                diagnostics=envelope.infeasibility_reasons,
            )

        if tuple(covariance.instrument_ids) != inst_ids or tuple(envelope.instrument_ids) != inst_ids:
            raise ValueError("Instrument ordering mismatch across envelope, covariance, and instruments")

        cov_matrix = np.asarray(covariance.covariance_matrix, dtype=np.float64)
        if cov_matrix.shape != (n, n) or not np.all(np.isfinite(cov_matrix)):
            raise ValueError("Covariance matrix must be finite and match instrument count")

        mu_inst = (
            np.asarray(expected_returns, dtype=np.float64)
            if expected_returns is not None
            else estimate_shrunk_expected_returns(
                market_view,
                inst_ids,
                shrinkage=self.config.expected_return_shrinkage,
                ewma_decay=self.config.ewma_return_decay,
            )
        )
        if mu_inst.shape != (n,) or not np.all(np.isfinite(mu_inst)):
            raise ValueError("Expected returns vector must be finite and match instrument count")

        mu_cash = float(market_view.current_cash_daily_return)
        mu_full = np.concatenate([mu_inst, [mu_cash]])

        sigma_full = np.zeros((n + 1, n + 1), dtype=np.float64)
        sigma_full[:n, :n] = 0.5 * (cov_matrix + cov_matrix.T)

        w_prev_inst = np.array([max(0.0, float(current_weights.get(iid, 0.0))) for iid in inst_ids], dtype=np.float64)
        if current_cash_weight is None:
            cash_prev = max(0.0, 1.0 - float(np.sum(w_prev_inst)))
        else:
            cash_prev = max(0.0, float(current_cash_weight))
        x_prev = np.concatenate([w_prev_inst, [cash_prev]])
        prev_sum = float(np.sum(x_prev))
        if prev_sum > 0.0:
            x_prev /= prev_sum

        gamma_c = float(self.risk_aversion_by_profile[envelope.risk_profile])
        lambda_tc = float(self.config.turnover_penalty)

        def objective_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            sigma_x = sigma_full @ x
            diff = x - x_prev
            val = 0.5 * float(x @ sigma_x) - gamma_c * float(mu_full @ x) + lambda_tc * float(diff @ diff)
            grad = sigma_x - gamma_c * mu_full + 2.0 * lambda_tc * diff
            return val, grad

        bounds = [
            (envelope.min_instrument_weights[iid], envelope.max_instrument_weights[iid])
            for iid in inst_ids
        ] + [(envelope.min_cash_weight, envelope.max_cash_weight)]

        daily_var_ceiling = (envelope.portfolio_volatility_ceiling ** 2) / TRADING_DAYS_PER_YEAR
        constraints = self._linear_constraints(envelope, inst_tuple)
        constraints.append({
            "type": "ineq",
            "fun": lambda x: float(daily_var_ceiling - x @ sigma_full @ x),
            "jac": lambda x: -2.0 * (sigma_full @ x),
        })

        # Start from a feasible low-risk anchor if available (never blindly from an infeasible x_prev).
        x0 = self._build_lp_anchor(envelope, cov_matrix, inst_tuple, prefer_inverse_vol=False)
        if x0 is None:
            x0 = x_prev.copy()
        else:
            ok_prev, _ = verify_allocation(x_prev, envelope, cov_matrix, inst_tuple, tol=self.config.constraint_tolerance)
            if ok_prev:
                x0 = x_prev.copy()

        diagnostics: list[str] = []
        fallback_count = 0

        if force_solver_failure:
            solver_success = False
            solver_message = "Forced solver failure for diagnostic/fallback testing"
            raw_x = None
        else:
            res = minimize(
                fun=objective_and_grad,
                x0=x0,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": self.config.max_iter, "ftol": self.config.ftol},
            )
            solver_success = bool(res.success)
            solver_message = str(res.message)
            raw_x = res.x

        if solver_success and raw_x is not None:
            verified, failures = verify_allocation(
                raw_x, envelope, cov_matrix, inst_tuple, tol=self.config.constraint_tolerance
            )
            if verified:
                clean_x = _clean_verified_vector(raw_x, envelope, inst_tuple)
                clean_ok, clean_failures = verify_allocation(
                    clean_x, envelope, cov_matrix, inst_tuple, tol=self.config.constraint_tolerance
                )
                if clean_ok:
                    obj_val, _ = objective_and_grad(clean_x)
                    ann_vol = float(np.sqrt(max(0.0, float(clean_x @ sigma_full @ clean_x))) * np.sqrt(TRADING_DAYS_PER_YEAR))
                    return AllocationResult(
                        status=AllocationStatus.OPTIMAL,
                        weights={iid: float(clean_x[i]) for i, iid in enumerate(inst_ids)},
                        cash_weight=float(clean_x[n]),
                        expected_daily_return=float(mu_full @ clean_x),
                        expected_annual_volatility=ann_vol,
                        objective_value=obj_val,
                        solver_success=True,
                        solver_message=solver_message,
                        solver_fallback_count=0,
                        diagnostics=(),
                    )
                diagnostics.extend(clean_failures)
            else:
                diagnostics.extend(failures)
        else:
            diagnostics.append(f"SLSQP failed: {solver_message}")

        # SLSQP failed or produced an invalid vector -> invoke deterministic fallback.
        fallback_count = 1
        fb_x, fb_notes = self._deterministic_feasible_fallback(envelope, cov_matrix, inst_tuple)
        diagnostics.extend(fb_notes)
        if fb_x is not None:
            obj_val, _ = objective_and_grad(fb_x)
            ann_vol = float(np.sqrt(max(0.0, float(fb_x @ sigma_full @ fb_x))) * np.sqrt(TRADING_DAYS_PER_YEAR))
            return AllocationResult(
                status=AllocationStatus.FALLBACK_USED,
                weights={iid: float(fb_x[i]) for i, iid in enumerate(inst_ids)},
                cash_weight=float(fb_x[n]),
                expected_daily_return=float(mu_full @ fb_x),
                expected_annual_volatility=ann_vol,
                objective_value=obj_val,
                solver_success=False,
                solver_message=solver_message,
                solver_fallback_count=fallback_count,
                diagnostics=tuple(diagnostics),
            )

        return AllocationResult(
            status=AllocationStatus.NO_FEASIBLE_ALLOCATION,
            weights=None,
            cash_weight=None,
            expected_daily_return=None,
            expected_annual_volatility=None,
            objective_value=None,
            solver_success=False,
            solver_message=solver_message,
            solver_fallback_count=fallback_count,
            diagnostics=tuple(diagnostics),
        )

