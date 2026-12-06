from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.engine.allocation import estimate_shrunk_expected_returns
from src.engine.covariance import CovarianceEstimate, EWMACovarianceEngine, TRADING_DAYS_PER_YEAR
from src.models.agents import MarketSnapshot
from src.models.market import MarketView


@dataclass(frozen=True)
class MarketResearchOutput:
    """Shared daily output of MarketResearchAgent consumed by all clients on day d."""

    snapshot: MarketSnapshot
    covariance: CovarianceEstimate
    expected_returns_vec: np.ndarray
    market_view: MarketView


class MarketResearchAgent:
    """Computes shared regime, volatility, expected-return, and EWMA covariance indicators once per day."""

    def __init__(
        self,
        covariance_engine: EWMACovarianceEngine | None = None,
        lookback_window: int = 60,
        return_shrinkage: float = 0.60,
    ) -> None:
        self.covariance_engine = covariance_engine or EWMACovarianceEngine()
        self.lookback_window = int(lookback_window)
        self.return_shrinkage = float(return_shrinkage)

    def analyze(self, market_view: MarketView) -> MarketResearchOutput:
        """Analyze strictly historical data up to market_view.as_of_day (d - 1)."""
        decision_day = market_view.as_of_day
        execution_day = decision_day + 1
        ids = market_view.instrument_ids
        n = len(ids)

        cov_est = self.covariance_engine.estimate_from_market_view(
            market_view,
            instrument_ids=ids,
            window=self.lookback_window,
            use_log_returns=True,
        )
        mu_vec = estimate_shrunk_expected_returns(
            market_view,
            ids,
            shrinkage=self.return_shrinkage,
            ewma_decay=self.covariance_engine.ewma_lambda,
            window=self.lookback_window,
        )

        # Equal-weight tradable market annualized volatility indicator.
        eq_w = np.full(n, 1.0 / n, dtype=np.float64)
        mkt_daily_var = float(eq_w @ cov_est.covariance_matrix @ eq_w)
        mkt_ann_vol = float(np.sqrt(max(0.0, mkt_daily_var)) * np.sqrt(TRADING_DAYS_PER_YEAR))

        regimes = market_view.regime_history()
        current_regime = market_view.current_regime
        previous_regime = regimes[-2] if len(regimes) >= 2 else None
        regime_changed = previous_regime is not None and previous_regime != current_regime

        closing_prices = market_view.closing_prices()
        ann_vol_map = cov_est.annualized_volatility_map()
        exp_ret_map = {iid: float(mu_vec[i]) for i, iid in enumerate(ids)}

        snapshot = MarketSnapshot(
            decision_day=decision_day,
            execution_day=execution_day,
            regime=current_regime,
            previous_regime=previous_regime,
            regime_changed=regime_changed,
            market_annual_volatility=mkt_ann_vol,
            cash_daily_return=market_view.current_cash_daily_return,
            closing_prices=closing_prices,
            expected_daily_returns=exp_ret_map,
            instrument_annual_volatilities=ann_vol_map,
        )
        return MarketResearchOutput(
            snapshot=snapshot,
            covariance=cov_est,
            expected_returns_vec=mu_vec,
            market_view=market_view,
        )

