from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

from src.data.instrument_universe import build_default_instrument_universe
from src.data.market_feed import HistoricalMarketFeed
from src.models.instrument import AssetClass
from src.models.market import InstrumentSpec, MarketBar, MarketDaySnapshot, MarketRegime

TRADING_DAYS_PER_YEAR = 252
CENT = Decimal("0.01")
REGIME_ORDER = (MarketRegime.NORMAL, MarketRegime.RATE_SHOCK, MarketRegime.CRASH)


def validate_correlation_matrix(matrix: np.ndarray, *, atol: float = 1e-8) -> np.ndarray:
    """Verify symmetry, unit diagonal, finite entries, and positive definiteness."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Correlation matrix must be square, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Correlation matrix contains non-finite values")
    if not np.allclose(arr, arr.T, atol=atol):
        raise ValueError("Correlation matrix is not symmetric")
    if not np.allclose(np.diag(arr), 1.0, atol=atol):
        raise ValueError("Correlation matrix must have unit diagonal")
    if np.any(arr < -1.0 - atol) or np.any(arr > 1.0 + atol):
        raise ValueError("Correlation entries must lie in [-1, 1]")
    sym = 0.5 * (arr + arr.T)
    try:
        cholesky = np.linalg.cholesky(sym)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Correlation matrix is not positive definite") from exc
    return cholesky


def _build_correlation_from_factors(loadings: np.ndarray) -> np.ndarray:
    """Construct a valid unit-diagonal positive-definite correlation matrix from factor loadings."""
    row_norm_sq = np.sum(loadings ** 2, axis=1)
    if np.any(row_norm_sq >= 1.0):
        raise ValueError("Each instrument factor loading norm^2 must be strictly < 1.0")
    corr = loadings @ loadings.T
    np.fill_diagonal(corr, 1.0)
    return 0.5 * (corr + corr.T)


@dataclass(frozen=True)
class RegimeParameters:
    """Daily-calibrated parameters (specified in annualized intuitive terms) for a market regime."""

    regime: MarketRegime
    annual_mean_returns: np.ndarray
    annual_volatilities: np.ndarray
    correlation_matrix: np.ndarray
    jump_probability: float
    jump_mean: np.ndarray
    jump_std: np.ndarray
    cash_annual_rate: float
    volume_multiplier: float = 1.0
    intraday_range_multiplier: float = 0.60


@dataclass(frozen=True)
class MarketSimulationConfig:
    """Configurable parameters for deterministic three-regime market generation.

    Default financial assumptions (252 trading days/year):
    - NORMAL: positive equity risk premia (6.8%–12%), modest bond carry (3.8%–5.2%),
      gold/commodity diversification, mild negative equity-bond correlation (-0.22),
      rare minor idiosyncratic/macro jumps (p=0.005).
    - RATE_SHOCK: inflation/yield surge causes duration-scaled bond losses (especially
      long sovereigns) and equity multiple compression; stock-bond correlation flips
      positive (+0.55) while commodities rally; higher jump probability (p=0.03)
      with negative rate-shock jumps on bonds and growth equities.
    - CRASH: liquidity squeeze and risk-off repricing; equities and HY credit drop sharply
      with volatility 2.2x–2.8x and equity correlations converging toward ~0.85–0.90;
      high-grade sovereigns and gold rally as safe havens (-0.40 equity correlation);
      crash jumps (p=0.08) produce sharp negative equity/credit/commodity shocks.
    """

    seed: int = 42
    warmup_days: int = 60
    live_days: int = 500
    start_date: date = date(2025, 1, 2)
    initial_regime: MarketRegime = MarketRegime.NORMAL
    transition_matrix: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [0.970, 0.020, 0.010],  # NORMAL -> NORMAL / RATE_SHOCK / CRASH
                [0.120, 0.850, 0.030],  # RATE_SHOCK -> ...
                [0.100, 0.050, 0.850],  # CRASH -> ...
            ],
            dtype=np.float64,
        )
    )
    regime_schedule: dict[int, MarketRegime] | None = None

    @property
    def total_days(self) -> int:
        return self.warmup_days + self.live_days


def default_regime_parameters(specs: tuple[InstrumentSpec, ...]) -> dict[MarketRegime, RegimeParameters]:
    """Construct validated financial regime parameters aligned to the instrument universe."""
    n = len(specs)
    loadings_normal = np.zeros((n, 5), dtype=np.float64)
    loadings_rate = np.zeros((n, 5), dtype=np.float64)
    loadings_crash = np.zeros((n, 5), dtype=np.float64)

    mu_norm = np.array([float(s.annual_expected_return) for s in specs], dtype=np.float64)
    vol_norm = np.array([float(s.annual_volatility) for s in specs], dtype=np.float64)

    mu_rate = np.empty(n, dtype=np.float64)
    vol_rate = np.empty(n, dtype=np.float64)
    j_mean_rate = np.zeros(n, dtype=np.float64)
    j_std_rate = np.full(n, 0.005, dtype=np.float64)

    mu_crash = np.empty(n, dtype=np.float64)
    vol_crash = np.empty(n, dtype=np.float64)
    j_mean_crash = np.zeros(n, dtype=np.float64)
    j_std_crash = np.full(n, 0.012, dtype=np.float64)

    for idx, spec in enumerate(specs):
        inst = spec.instrument
        iid = inst.instrument_id
        if inst.asset_class == AssetClass.EQUITY:
            beta_scale = {2: 0.72, 3: 0.85, 4: 0.90, 5: 0.92}.get(inst.risk_tier, 0.85)
            loadings_normal[idx] = [beta_scale, -0.22, 0.15, 0.15, 0.03]
            loadings_rate[idx] = [0.65, 0.55, 0.15, -0.10, 0.00]
            loadings_crash[idx] = [0.92, -0.25, 0.12, 0.10, -0.15]

            mu_rate[idx] = -0.12 - 0.04 * (inst.risk_tier - 2)
            vol_rate[idx] = vol_norm[idx] * 1.45
            j_mean_rate[idx] = -0.018 if "TECH" in iid else -0.010

            mu_crash[idx] = -0.35 - 0.06 * (inst.risk_tier - 2)
            vol_crash[idx] = vol_norm[idx] * 2.40
            j_mean_crash[idx] = -0.045 - 0.006 * (inst.risk_tier - 2)
        elif inst.asset_class == AssetClass.GOVERNMENT_BOND:
            dur = 0.25 if "SHORT" in iid else (0.60 if "INTER" in iid else 0.88)
            loadings_normal[idx] = [-0.18, dur, 0.05, -0.10, 0.20]
            loadings_rate[idx] = [0.35 * dur, 0.75 * dur + 0.15, 0.10, -0.15, 0.05]
            loadings_crash[idx] = [-0.45 * dur, 0.70, -0.10, -0.10, 0.30]

            mu_rate[idx] = 0.025 if "SHORT" in iid else (-0.10 if "INTER" in iid else -0.22)
            vol_rate[idx] = vol_norm[idx] * (1.25 if "SHORT" in iid else 1.85)
            j_mean_rate[idx] = -0.002 if "SHORT" in iid else (-0.012 if "INTER" in iid else -0.025)

            mu_crash[idx] = 0.045 if "SHORT" in iid else (0.09 if "INTER" in iid else 0.14)
            vol_crash[idx] = vol_norm[idx] * 1.60
            j_mean_crash[idx] = 0.003 if "SHORT" in iid else 0.012
        elif inst.asset_class == AssetClass.CORPORATE_BOND:
            if "HY" in iid:
                loadings_normal[idx] = [0.55, 0.20, 0.65, 0.10, 0.00]
                loadings_rate[idx] = [0.50, 0.45, 0.50, -0.05, 0.00]
                loadings_crash[idx] = [0.78, -0.05, 0.48, 0.10, -0.10]
                mu_rate[idx] = -0.11
                vol_rate[idx] = vol_norm[idx] * 1.60
                j_mean_rate[idx] = -0.014
                mu_crash[idx] = -0.26
                vol_crash[idx] = vol_norm[idx] * 2.25
                j_mean_crash[idx] = -0.032
            else:
                dur = 0.30 if "SHORT" in iid else 0.65
                loadings_normal[idx] = [0.10, dur, 0.40, -0.05, 0.10]
                loadings_rate[idx] = [0.35, 0.68, 0.30, -0.10, 0.00]
                loadings_crash[idx] = [0.25, 0.35, 0.60, 0.00, 0.10]
                mu_rate[idx] = -0.015 if "SHORT" in iid else -0.11
                vol_rate[idx] = vol_norm[idx] * 1.55
                j_mean_rate[idx] = -0.004 if "SHORT" in iid else -0.014
                mu_crash[idx] = -0.015 if "SHORT" in iid else -0.05
                vol_crash[idx] = vol_norm[idx] * 1.80
                j_mean_crash[idx] = -0.008
        elif inst.asset_class == AssetClass.GOLD:
            loadings_normal[idx] = [0.05, 0.20, 0.00, 0.30, 0.78]
            loadings_rate[idx] = [-0.15, -0.10, 0.00, 0.45, 0.70]
            loadings_crash[idx] = [-0.35, 0.30, -0.10, 0.05, 0.75]
            mu_rate[idx] = 0.04
            vol_rate[idx] = vol_norm[idx] * 1.35
            j_mean_rate[idx] = 0.004
            mu_crash[idx] = 0.12
            vol_crash[idx] = vol_norm[idx] * 1.55
            j_mean_crash[idx] = 0.015
        else:  # COMMODITY
            loadings_normal[idx] = [0.32, -0.05, 0.10, 0.75, 0.22]
            loadings_rate[idx] = [-0.15, -0.35, 0.00, 0.72, 0.25]
            loadings_crash[idx] = [0.60, -0.15, 0.20, 0.60, -0.10]
            mu_rate[idx] = 0.16
            vol_rate[idx] = vol_norm[idx] * 1.50
            j_mean_rate[idx] = 0.010
            mu_crash[idx] = -0.22
            vol_crash[idx] = vol_norm[idx] * 1.95
            j_mean_crash[idx] = -0.025

    return {
        MarketRegime.NORMAL: RegimeParameters(
            regime=MarketRegime.NORMAL,
            annual_mean_returns=mu_norm,
            annual_volatilities=vol_norm,
            correlation_matrix=_build_correlation_from_factors(loadings_normal),
            jump_probability=0.005,
            jump_mean=np.zeros(n, dtype=np.float64),
            jump_std=np.full(n, 0.004, dtype=np.float64),
            cash_annual_rate=0.035,
            volume_multiplier=1.0,
            intraday_range_multiplier=0.55,
        ),
        MarketRegime.RATE_SHOCK: RegimeParameters(
            regime=MarketRegime.RATE_SHOCK,
            annual_mean_returns=mu_rate,
            annual_volatilities=vol_rate,
            correlation_matrix=_build_correlation_from_factors(loadings_rate),
            jump_probability=0.030,
            jump_mean=j_mean_rate,
            jump_std=j_std_rate,
            cash_annual_rate=0.055,
            volume_multiplier=1.45,
            intraday_range_multiplier=0.75,
        ),
        MarketRegime.CRASH: RegimeParameters(
            regime=MarketRegime.CRASH,
            annual_mean_returns=mu_crash,
            annual_volatilities=vol_crash,
            correlation_matrix=_build_correlation_from_factors(loadings_crash),
            jump_probability=0.080,
            jump_mean=j_mean_crash,
            jump_std=j_std_crash,
            cash_annual_rate=0.020,
            volume_multiplier=2.20,
            intraday_range_multiplier=1.00,
        ),
    }


def _quantize_price(value: float) -> Decimal:
    dec = Decimal(str(round(value, 2))).quantize(CENT, rounding=ROUND_HALF_UP)
    return max(dec, CENT)


def _quantize_volume(value: float) -> Decimal:
    return max(Decimal(str(int(round(value)))), Decimal("1"))


class SyntheticMarketGenerator:
    """Deterministic multi-regime correlated log-return market generator."""

    def __init__(
        self,
        config: MarketSimulationConfig | None = None,
        universe: tuple[InstrumentSpec, ...] | None = None,
        regime_params: dict[MarketRegime, RegimeParameters] | None = None,
    ) -> None:
        self.config = config or MarketSimulationConfig()
        self.universe = universe or build_default_instrument_universe()
        if not self.universe:
            raise ValueError("Instrument universe cannot be empty")
        if self.config.warmup_days < 0 or self.config.live_days < 0 or self.config.total_days < 1:
            raise ValueError("Simulation horizon days must be valid and total_days >= 1")

        trans = np.asarray(self.config.transition_matrix, dtype=np.float64)
        if trans.shape != (3, 3) or np.any(trans < 0) or not np.allclose(trans.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("Regime transition_matrix must be a 3x3 row-stochastic matrix")
        self._transition_matrix = trans

        self.regime_params = regime_params or default_regime_parameters(self.universe)
        n = len(self.universe)
        self._cholesky: dict[MarketRegime, np.ndarray] = {}
        self._daily_mu: dict[MarketRegime, np.ndarray] = {}
        self._daily_sigma: dict[MarketRegime, np.ndarray] = {}
        for regime in REGIME_ORDER:
            if regime not in self.regime_params:
                raise ValueError(f"Missing RegimeParameters for {regime}")
            rp = self.regime_params[regime]
            if rp.annual_mean_returns.shape != (n,) or rp.annual_volatilities.shape != (n,):
                raise ValueError(f"Regime {regime} vector length does not match universe size {n}")
            if np.any(rp.annual_volatilities <= 0):
                raise ValueError(f"Regime {regime} volatilities must be strictly positive")
            if not (0.0 <= rp.jump_probability <= 1.0):
                raise ValueError(f"Regime {regime} jump_probability must be in [0, 1]")
            self._cholesky[regime] = validate_correlation_matrix(rp.correlation_matrix)
            daily_sigma = rp.annual_volatilities / np.sqrt(TRADING_DAYS_PER_YEAR)
            self._daily_sigma[regime] = daily_sigma
            self._daily_mu[regime] = (rp.annual_mean_returns / TRADING_DAYS_PER_YEAR) - 0.5 * (daily_sigma ** 2)

    def _next_business_date(self, prev_date: date) -> date:
        nxt = prev_date + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return nxt

    def generate(self) -> HistoricalMarketFeed:
        """Generate total_days (default 60 warm-up + 500 live = 560) daily market snapshots.

        Prefix invariance: RNG variates are drawn strictly step-by-step per trading day
        using fixed-size draws so generating T1 days vs T2 days (T1 < T2) with the same
        seed produces identical bars, prices, volumes, and regimes on days 0..T1-1.
        """
        rng = np.random.default_rng(self.config.seed)
        n = len(self.universe)
        total_days = self.config.total_days
        schedule = self.config.regime_schedule or {}

        base_volumes = np.array([float(spec.base_daily_volume) for spec in self.universe], dtype=np.float64)
        prices = np.array([float(spec.starting_price) for spec in self.universe], dtype=np.float64)

        regime = schedule.get(0, self.config.initial_regime)
        current_date = self.config.start_date
        snapshots: list[MarketDaySnapshot] = []

        rp0 = self.regime_params[regime]
        day0_bars = []
        for idx, spec in enumerate(self.universe):
            p0 = _quantize_price(prices[idx])
            day0_bars.append(
                MarketBar(
                    trading_day=0,
                    calendar_date=current_date,
                    instrument_id=spec.instrument_id,
                    open=p0,
                    high=p0,
                    low=p0,
                    close=p0,
                    volume=_quantize_volume(base_volumes[idx] * rp0.volume_multiplier),
                )
            )
        snapshots.append(
            MarketDaySnapshot(
                trading_day=0,
                calendar_date=current_date,
                regime=regime,
                cash_daily_return=Decimal(str(round(rp0.cash_annual_rate / TRADING_DAYS_PER_YEAR, 8))),
                bars=tuple(day0_bars),
            )
        )

        regime_to_idx = {r: i for i, r in enumerate(REGIME_ORDER)}
        for day in range(1, total_days):
            current_date = self._next_business_date(current_date)
            u_regime = float(rng.random())
            if day in schedule:
                regime = schedule[day]
            else:
                probs = self._transition_matrix[regime_to_idx[regime]]
                cum = np.cumsum(probs)
                next_idx = int(np.searchsorted(cum, u_regime, side="right"))
                regime = REGIME_ORDER[min(next_idx, len(REGIME_ORDER) - 1)]

            rp = self.regime_params[regime]
            mu_s = self._daily_mu[regime]
            sigma_s = self._daily_sigma[regime]
            L_s = self._cholesky[regime]

            eps = rng.standard_normal(n)
            u_jump = float(rng.random())
            z_jump = rng.standard_normal(n)
            z_gap = rng.standard_normal(n)
            u_wick = rng.random((n, 2))
            z_vol = rng.standard_normal(n)

            jump_vec = (rp.jump_mean + rp.jump_std * z_jump) if u_jump < rp.jump_probability else np.zeros(n)
            log_ret = mu_s + sigma_s * (L_s @ eps) + jump_vec
            log_ret = np.clip(log_ret, -0.50, 0.50)

            prev_prices = prices
            new_prices = prev_prices * np.exp(log_ret)
            overnight_gap = 0.15 * sigma_s * z_gap
            open_prices = prev_prices * np.exp(overnight_gap)

            wick_scale = rp.intraday_range_multiplier * sigma_s
            upper_wick = np.exp(wick_scale * np.abs(u_wick[:, 0]))
            lower_wick = np.exp(-wick_scale * np.abs(u_wick[:, 1]))
            high_prices = np.maximum(open_prices, new_prices) * upper_wick
            low_prices = np.minimum(open_prices, new_prices) * lower_wick

            vol_multiplier = rp.volume_multiplier * np.exp(0.20 * z_vol + 1.5 * np.abs(log_ret))
            volumes = base_volumes * vol_multiplier

            bars: list[MarketBar] = []
            for idx, spec in enumerate(self.universe):
                open_d = _quantize_price(float(open_prices[idx]))
                close_d = _quantize_price(float(new_prices[idx]))
                high_d = max(_quantize_price(float(high_prices[idx])), open_d, close_d)
                low_d = min(_quantize_price(float(low_prices[idx])), open_d, close_d)
                low_d = max(low_d, CENT)
                bars.append(
                    MarketBar(
                        trading_day=day,
                        calendar_date=current_date,
                        instrument_id=spec.instrument_id,
                        open=open_d,
                        high=high_d,
                        low=low_d,
                        close=close_d,
                        volume=_quantize_volume(float(volumes[idx])),
                    )
                )
            prices = new_prices
            snapshots.append(
                MarketDaySnapshot(
                    trading_day=day,
                    calendar_date=current_date,
                    regime=regime,
                    cash_daily_return=Decimal(str(round(rp.cash_annual_rate / TRADING_DAYS_PER_YEAR, 8))),
                    bars=tuple(bars),
                )
            )

        instruments = tuple(spec.instrument for spec in self.universe)
        return HistoricalMarketFeed(
            instruments=instruments,
            snapshots=tuple(snapshots),
            warmup_days=self.config.warmup_days,
        )

