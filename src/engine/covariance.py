from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.models.market import MarketView

FROZEN_EWMA_LAMBDA = 0.94
FROZEN_SHRINKAGE_ALPHA = 0.10
DEFAULT_REGULARIZATION_EPSILON = 1e-8
TRADING_DAYS_PER_YEAR = 252


class InsufficientHistoryError(ValueError):
    """Raised when historical return observations are insufficient for covariance estimation."""


@dataclass(frozen=True)
class CovarianceEstimate:
    """Container for regularized EWMA covariance and derived risk matrices."""

    instrument_ids: tuple[str, ...]
    covariance_matrix: np.ndarray
    raw_ewma_matrix: np.ndarray
    volatilities: np.ndarray
    annualized_volatilities: np.ndarray
    correlation_matrix: np.ndarray
    estimation_window: int
    ewma_lambda: float
    shrinkage_alpha: float
    regularization_applied: float

    def volatility_map(self) -> dict[str, float]:
        return {iid: float(vol) for iid, vol in zip(self.instrument_ids, self.volatilities)}

    def annualized_volatility_map(self) -> dict[str, float]:
        return {iid: float(vol) for iid, vol in zip(self.instrument_ids, self.annualized_volatilities)}


class EWMACovarianceEngine:
    """EWMA covariance estimator with diagonal shrinkage and PD safeguards.

    Parameters
    ----------
    ewma_lambda:
        Exponential decay factor (frozen default: 0.94).
    shrinkage_alpha:
        Diagonal shrinkage intensity toward diag(Sigma_EWMA) (frozen default: 0.10).
    regularization_epsilon:
        Minimum eigenvalue / variance floor used to guarantee positive definiteness.
    min_observations:
        Minimum number of historical return rows required to compute an estimate.
    annualization_factor:
        Trading days per year (default: 252).
    """

    def __init__(
        self,
        ewma_lambda: float = FROZEN_EWMA_LAMBDA,
        shrinkage_alpha: float = FROZEN_SHRINKAGE_ALPHA,
        regularization_epsilon: float = DEFAULT_REGULARIZATION_EPSILON,
        min_observations: int = 2,
        annualization_factor: int = TRADING_DAYS_PER_YEAR,
    ) -> None:
        if not (0.0 < ewma_lambda < 1.0):
            raise ValueError(f"ewma_lambda must be in (0, 1), got {ewma_lambda}")
        if not (0.0 <= shrinkage_alpha <= 1.0):
            raise ValueError(f"shrinkage_alpha must be in [0, 1], got {shrinkage_alpha}")
        if regularization_epsilon <= 0.0:
            raise ValueError(f"regularization_epsilon must be positive, got {regularization_epsilon}")
        if min_observations < 1:
            raise ValueError(f"min_observations must be >= 1, got {min_observations}")
        if annualization_factor < 1:
            raise ValueError(f"annualization_factor must be >= 1, got {annualization_factor}")

        self.ewma_lambda = float(ewma_lambda)
        self.shrinkage_alpha = float(shrinkage_alpha)
        self.regularization_epsilon = float(regularization_epsilon)
        self.min_observations = int(min_observations)
        self.annualization_factor = int(annualization_factor)

    def estimate(
        self,
        returns: np.ndarray,
        instrument_ids: Sequence[str],
        *,
        initial_cov: np.ndarray | None = None,
    ) -> CovarianceEstimate:
        """Compute regularized EWMA covariance from historical return matrix (T x N).

        Initialization:
          - If ``initial_cov`` is supplied, recursion starts from ``initial_cov`` and updates
            over all rows ``t = 0 .. T-1``.
          - Otherwise, ``Sigma_0 = r_0 r_0^T`` and recursion updates over ``t = 1 .. T-1``.
        """
        r = np.asarray(returns, dtype=np.float64)
        ids = tuple(instrument_ids)
        n = len(ids)
        if n == 0:
            raise ValueError("instrument_ids must not be empty")
        if r.ndim != 2 or r.shape[1] != n:
            raise ValueError(f"Expected returns shape (T, {n}), got {r.shape}")
        if not np.all(np.isfinite(r)):
            raise ValueError("Historical returns contain NaN or infinite values")

        t_obs = r.shape[0]
        if t_obs < self.min_observations:
            raise InsufficientHistoryError(
                f"Insufficient return history: got {t_obs} observations, require at least {self.min_observations}"
            )

        lam = self.ewma_lambda
        one_minus_lam = 1.0 - lam

        if initial_cov is not None:
            sigma_ewma = np.array(initial_cov, dtype=np.float64, copy=True)
            if sigma_ewma.shape != (n, n):
                raise ValueError(f"initial_cov must have shape ({n}, {n}), got {sigma_ewma.shape}")
            if not np.all(np.isfinite(sigma_ewma)):
                raise ValueError("initial_cov contains non-finite values")
            sigma_ewma = 0.5 * (sigma_ewma + sigma_ewma.T)
            start_idx = 0
        else:
            sigma_ewma = np.outer(r[0], r[0])
            start_idx = 1

        for idx in range(start_idx, t_obs):
            rt = r[idx]
            sigma_ewma = lam * sigma_ewma + one_minus_lam * np.outer(rt, rt)

        sigma_ewma = 0.5 * (sigma_ewma + sigma_ewma.T)

        # Diagonal shrinkage: Sigma_reg = (1 - alpha) * Sigma_EWMA + alpha * diag(Sigma_EWMA)
        alpha = self.shrinkage_alpha
        diag_ewma = np.diag(np.diag(sigma_ewma))
        sigma_reg = (1.0 - alpha) * sigma_ewma + alpha * diag_ewma
        sigma_reg = 0.5 * (sigma_reg + sigma_reg.T)

        # Handle zero-volatility / near-zero-variance instruments cleanly.
        eps = self.regularization_epsilon
        reg_added = 0.0
        diag_vals = np.diag(sigma_reg).copy()
        if np.any(diag_vals < eps):
            for i in range(n):
                if sigma_reg[i, i] < eps:
                    delta = eps - sigma_reg[i, i]
                    sigma_reg[i, i] = eps
                    reg_added = max(reg_added, float(delta))

        # Guarantee strict positive definiteness via eigenvalue floor + Cholesky verification.
        min_eig = float(np.min(np.linalg.eigvalsh(sigma_reg)))
        if min_eig < eps:
            jitter = (eps - min_eig) + eps
            sigma_reg = sigma_reg + jitter * np.eye(n, dtype=np.float64)
            sigma_reg = 0.5 * (sigma_reg + sigma_reg.T)
            reg_added += jitter

        # Final Cholesky verification (raises LinAlgError only if severely corrupted).
        try:
            np.linalg.cholesky(sigma_reg)
        except np.linalg.LinAlgError:
            extra = eps * 100.0
            sigma_reg = sigma_reg + extra * np.eye(n, dtype=np.float64)
            sigma_reg = 0.5 * (sigma_reg + sigma_reg.T)
            np.linalg.cholesky(sigma_reg)
            reg_added += extra

        variances = np.diag(sigma_reg)
        vols = np.sqrt(variances)
        ann_vols = vols * np.sqrt(float(self.annualization_factor))

        denom = np.outer(vols, vols)
        corr = np.divide(sigma_reg, denom, out=np.eye(n, dtype=np.float64), where=denom > 0.0)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
        corr = np.clip(corr, -1.0, 1.0)

        for arr in (sigma_ewma, sigma_reg, vols, ann_vols, corr):
            arr.setflags(write=False)

        return CovarianceEstimate(
            instrument_ids=ids,
            covariance_matrix=sigma_reg,
            raw_ewma_matrix=sigma_ewma,
            volatilities=vols,
            annualized_volatilities=ann_vols,
            correlation_matrix=corr,
            estimation_window=t_obs,
            ewma_lambda=lam,
            shrinkage_alpha=alpha,
            regularization_applied=reg_added,
        )

    def estimate_from_market_view(
        self,
        market_view: MarketView,
        instrument_ids: Sequence[str] | None = None,
        window: int | None = None,
        use_log_returns: bool = True,
    ) -> CovarianceEstimate:
        """Estimate regularized covariance strictly from MarketView observations <= as_of_day."""
        ids = tuple(instrument_ids) if instrument_ids is not None else market_view.instrument_ids
        returns = (
            market_view.history_log_returns(ids, window=window)
            if use_log_returns
            else market_view.history_simple_returns(ids, window=window)
        )
        return self.estimate(returns, ids)

