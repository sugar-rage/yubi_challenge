from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.models.client import ClientProfile, RiskProfile
from src.models.common import FrozenModel
from src.models.instrument import AssetClass, Instrument, LiquidityTier
from src.models.market import MarketRegime, MarketView
from src.models.policy import PolicyConstraints


class RiskOverride(FrozenModel):
    """Audit record for a Level 2 dynamic risk adjustment."""

    code: str
    level: int = 2
    description: str
    parameter: str
    previous_value: float
    new_value: float


@dataclass(frozen=True)
class StrategicProfileDefaults:
    """Level 3 normal strategic allocation bands and risk targets by RiskProfile."""

    asset_class_min: dict[AssetClass, float]
    asset_class_max: dict[AssetClass, float]
    min_cash_weight: float
    base_volatility_ceiling: float
    drawdown_warning: float
    drawdown_severe: float


STRATEGIC_DEFAULTS: dict[RiskProfile, StrategicProfileDefaults] = {
    RiskProfile.CONSERVATIVE: StrategicProfileDefaults(
        asset_class_min={
            AssetClass.EQUITY: 0.00,
            AssetClass.GOVERNMENT_BOND: 0.25,
            AssetClass.CORPORATE_BOND: 0.00,
            AssetClass.GOLD: 0.00,
            AssetClass.COMMODITY: 0.00,
            AssetClass.CASH: 0.05,
        },
        asset_class_max={
            AssetClass.EQUITY: 0.30,
            AssetClass.GOVERNMENT_BOND: 0.80,
            AssetClass.CORPORATE_BOND: 0.40,
            AssetClass.GOLD: 0.15,
            AssetClass.COMMODITY: 0.05,
            AssetClass.CASH: 1.00,
        },
        min_cash_weight=0.05,
        base_volatility_ceiling=0.08,
        drawdown_warning=0.04,
        drawdown_severe=0.08,
    ),
    RiskProfile.MODERATE: StrategicProfileDefaults(
        asset_class_min={
            AssetClass.EQUITY: 0.15,
            AssetClass.GOVERNMENT_BOND: 0.10,
            AssetClass.CORPORATE_BOND: 0.00,
            AssetClass.GOLD: 0.00,
            AssetClass.COMMODITY: 0.00,
            AssetClass.CASH: 0.03,
        },
        asset_class_max={
            AssetClass.EQUITY: 0.55,
            AssetClass.GOVERNMENT_BOND: 0.65,
            AssetClass.CORPORATE_BOND: 0.45,
            AssetClass.GOLD: 0.20,
            AssetClass.COMMODITY: 0.12,
            AssetClass.CASH: 1.00,
        },
        min_cash_weight=0.03,
        base_volatility_ceiling=0.13,
        drawdown_warning=0.07,
        drawdown_severe=0.12,
    ),
    RiskProfile.AGGRESSIVE: StrategicProfileDefaults(
        asset_class_min={
            AssetClass.EQUITY: 0.25,
            AssetClass.GOVERNMENT_BOND: 0.00,
            AssetClass.CORPORATE_BOND: 0.00,
            AssetClass.GOLD: 0.00,
            AssetClass.COMMODITY: 0.00,
            AssetClass.CASH: 0.02,
        },
        asset_class_max={
            AssetClass.EQUITY: 0.70,
            AssetClass.GOVERNMENT_BOND: 0.50,
            AssetClass.CORPORATE_BOND: 0.45,
            AssetClass.GOLD: 0.20,
            AssetClass.COMMODITY: 0.20,
            AssetClass.CASH: 1.00,
        },
        min_cash_weight=0.02,
        base_volatility_ceiling=0.20,
        drawdown_warning=0.10,
        drawdown_severe=0.18,
    ),
}


class RiskEnvelope(FrozenModel):
    """Client-specific dynamic constraint envelope produced under strict Level 1 > 2 > 3 precedence."""

    client_id: str
    risk_profile: RiskProfile
    as_of_day: int
    regime: MarketRegime
    instrument_ids: tuple[str, ...]
    min_instrument_weights: dict[str, float]
    max_instrument_weights: dict[str, float]
    asset_class_min_weights: dict[AssetClass, float]
    asset_class_max_weights: dict[AssetClass, float]
    min_cash_weight: float
    max_cash_weight: float
    min_liquid_weight: float
    max_turnover_weight: float
    portfolio_volatility_ceiling: float
    override_reasons: tuple[RiskOverride, ...]
    is_feasible: bool
    infeasibility_reasons: tuple[str, ...] = ()


def build_risk_envelope(
    client: ClientProfile,
    policy: PolicyConstraints,
    instruments: Sequence[Instrument],
    current_weights: dict[str, float],
    market_view: MarketView,
    current_volatility: float,
    current_drawdown: float,
    max_drawdown: float,
    regime: MarketRegime | None = None,
) -> RiskEnvelope:
    """Compute a three-tier RiskEnvelope without relaxing any Level 1 constraint.

    Precedence:
      LEVEL 1 (Non-overridable): ClientProfile & PolicyConstraints hard rules.
      LEVEL 2 (Dynamic Risk Overrides): Regime, drawdown, and volatility de-risking.
      LEVEL 3 (Strategic Allocation Bands): Normal risk-profile strategic targets.
    """
    if current_volatility < 0 or current_drawdown < 0 or max_drawdown < 0:
        raise ValueError("Volatility and drawdowns must be non-negative")

    active_regime = regime or market_view.current_regime
    inst_tuple = tuple(instruments)
    inst_ids = tuple(inst.instrument_id for inst in inst_tuple)
    strategic = STRATEGIC_DEFAULTS[client.risk_profile]
    overrides: list[RiskOverride] = []
    infeasibility: list[str] = []

    if policy.client_id != client.client_id:
        infeasibility.append("Policy client_id does not match ClientProfile client_id")
    if policy.max_instrument_risk_tier > client.max_suitable_risk_tier:
        infeasibility.append(
            f"Policy max_instrument_risk_tier ({policy.max_instrument_risk_tier}) "
            f"exceeds client suitability ({client.max_suitable_risk_tier})"
        )

    # LEVEL 1: Non-overridable hard constraints.
    effective_risk_ceiling = min(client.max_suitable_risk_tier, policy.max_instrument_risk_tier)
    restricted_ids = client.restricted_instrument_ids | policy.restricted_instrument_ids
    restricted_classes = client.restricted_asset_classes | policy.restricted_asset_classes
    l1_single_cap = float(policy.max_single_instrument_weight)
    l1_min_cash = float(policy.min_cash_weight)
    l1_min_liquid = float(policy.min_liquid_weight)

    l1_class_min: dict[AssetClass, float] = {}
    l1_class_max: dict[AssetClass, float] = {}
    for band in policy.asset_class_bands:
        l1_class_min[band.asset_class] = float(band.minimum_weight)
        l1_class_max[band.asset_class] = 0.0 if band.asset_class in restricted_classes else float(band.maximum_weight)
        if band.asset_class in restricted_classes and l1_class_min[band.asset_class] > 0.0:
            infeasibility.append(
                f"Level 1 conflict: restricted asset class {band.asset_class.value} has positive minimum weight"
            )

    l1_inst_min: dict[str, float] = {}
    l1_inst_max: dict[str, float] = {}
    for inst in inst_tuple:
        iid = inst.instrument_id
        if iid in restricted_ids or inst.asset_class in restricted_classes or inst.risk_tier > effective_risk_ceiling:
            l1_inst_min[iid] = 0.0
            l1_inst_max[iid] = 0.0
        elif not inst.is_tradeable:
            # Halted/suspended instruments cannot be traded; keep existing weight fixed if held.
            held = max(0.0, float(current_weights.get(iid, 0.0)))
            l1_inst_min[iid] = held
            l1_inst_max[iid] = held
        else:
            l1_inst_min[iid] = 0.0
            l1_inst_max[iid] = min(l1_single_cap, l1_class_max[inst.asset_class])

    # LEVEL 3: Strategic allocation bands clamped strictly inside Level 1 bounds.
    class_min: dict[AssetClass, float] = {}
    class_max: dict[AssetClass, float] = {}
    for ac in AssetClass:
        s_min = strategic.asset_class_min.get(ac, 0.0)
        s_max = strategic.asset_class_max.get(ac, 1.0)
        class_min[ac] = max(l1_class_min[ac], min(s_min, l1_class_max[ac]))
        class_max[ac] = min(l1_class_max[ac], max(s_max, l1_class_min[ac]))
        if class_min[ac] > class_max[ac]:
            class_min[ac] = l1_class_min[ac]

    min_cash = max(l1_min_cash, min(strategic.min_cash_weight, l1_class_max[AssetClass.CASH]))
    max_cash = l1_class_max[AssetClass.CASH]
    min_liquid = l1_min_liquid
    vol_ceiling = strategic.base_volatility_ceiling
    inst_max = dict(l1_inst_max)
    inst_min = dict(l1_inst_min)

    def _apply_class_max(ac: AssetClass, target: float, code: str, desc: str) -> None:
        # Level 2 can tighten (lower) caps, never exceed Level 1, and can relax soft Level 3 minimums.
        prev = class_max[ac]
        bounded = max(l1_class_min[ac], min(prev, target))
        if bounded < prev - 1e-12:
            class_max[ac] = bounded
            if class_min[ac] > bounded:
                class_min[ac] = max(l1_class_min[ac], min(class_min[ac], bounded))
            overrides.append(RiskOverride(
                code=code,
                description=desc,
                parameter=f"asset_class_max[{ac.value}]",
                previous_value=prev,
                new_value=bounded,
            ))

    def _relax_soft_min_to_level1(ac: AssetClass, code: str, desc: str) -> None:
        prev = class_min[ac]
        if prev > l1_class_min[ac] + 1e-12:
            class_min[ac] = l1_class_min[ac]
            overrides.append(RiskOverride(
                code=code,
                description=desc,
                parameter=f"asset_class_min[{ac.value}]",
                previous_value=prev,
                new_value=l1_class_min[ac],
            ))

    def _raise_min_cash(target: float, code: str, desc: str) -> None:
        nonlocal min_cash
        prev = min_cash
        bounded = min(max_cash, max(prev, target))
        if bounded > prev + 1e-12:
            min_cash = bounded
            if class_min[AssetClass.CASH] < bounded:
                class_min[AssetClass.CASH] = bounded
            overrides.append(RiskOverride(
                code=code,
                description=desc,
                parameter="min_cash_weight",
                previous_value=prev,
                new_value=bounded,
            ))

    def _raise_min_liquid(target: float, code: str, desc: str) -> None:
        nonlocal min_liquid
        prev = min_liquid
        bounded = min(1.0, max(prev, target))
        if bounded > prev + 1e-12:
            min_liquid = bounded
            overrides.append(RiskOverride(
                code=code,
                description=desc,
                parameter="min_liquid_weight",
                previous_value=prev,
                new_value=bounded,
            ))

    def _lower_vol_ceiling(target: float, code: str, desc: str) -> None:
        nonlocal vol_ceiling
        prev = vol_ceiling
        if target < prev - 1e-12:
            vol_ceiling = max(0.01, target)
            overrides.append(RiskOverride(
                code=code,
                description=desc,
                parameter="portfolio_volatility_ceiling",
                previous_value=prev,
                new_value=vol_ceiling,
            ))

    # LEVEL 2: Dynamic risk overrides.
    effective_dd = max(current_drawdown, max_drawdown)
    if effective_dd >= strategic.drawdown_severe:
        _relax_soft_min_to_level1(
            AssetClass.EQUITY,
            "DRAWDOWN_SEVERE_EQUITY_FLOOR_RELIEF",
            f"Severe drawdown ({effective_dd:.2%}) suspends strategic minimum equity weight",
        )
        _apply_class_max(
            AssetClass.EQUITY,
            class_max[AssetClass.EQUITY] * 0.45,
            "DRAWDOWN_SEVERE_EQUITY_CAP",
            f"Severe drawdown ({effective_dd:.2%}) cuts equity upper limit",
        )
        _apply_class_max(
            AssetClass.COMMODITY,
            class_max[AssetClass.COMMODITY] * 0.40,
            "DRAWDOWN_SEVERE_COMMODITY_CAP",
            f"Severe drawdown ({effective_dd:.2%}) cuts commodity upper limit",
        )
        _raise_min_cash(
            min_cash + 0.07,
            "DRAWDOWN_SEVERE_CASH_BUFFER",
            f"Severe drawdown ({effective_dd:.2%}) raises defensive cash buffer",
        )
        _lower_vol_ceiling(
            strategic.base_volatility_ceiling * 0.65,
            "DRAWDOWN_SEVERE_VOL_CAP",
            f"Severe drawdown ({effective_dd:.2%}) tightens portfolio volatility ceiling",
        )
    elif effective_dd >= strategic.drawdown_warning:
        _relax_soft_min_to_level1(
            AssetClass.EQUITY,
            "DRAWDOWN_WARNING_EQUITY_FLOOR_RELIEF",
            f"Drawdown warning ({effective_dd:.2%}) suspends strategic minimum equity weight",
        )
        _apply_class_max(
            AssetClass.EQUITY,
            class_max[AssetClass.EQUITY] * 0.70,
            "DRAWDOWN_WARNING_EQUITY_CAP",
            f"Drawdown warning ({effective_dd:.2%}) reduces equity upper limit",
        )
        _raise_min_cash(
            min_cash + 0.03,
            "DRAWDOWN_WARNING_CASH_BUFFER",
            f"Drawdown warning ({effective_dd:.2%}) raises cash buffer",
        )
        _lower_vol_ceiling(
            strategic.base_volatility_ceiling * 0.80,
            "DRAWDOWN_WARNING_VOL_CAP",
            f"Drawdown warning ({effective_dd:.2%}) tightens portfolio volatility ceiling",
        )

    if active_regime == MarketRegime.CRASH:
        crash_eq_cap = {
            RiskProfile.CONSERVATIVE: 0.12,
            RiskProfile.MODERATE: 0.25,
            RiskProfile.AGGRESSIVE: 0.40,
        }[client.risk_profile]
        _relax_soft_min_to_level1(
            AssetClass.EQUITY,
            "CRASH_REGIME_EQUITY_FLOOR_RELIEF",
            "Crash regime suspends strategic minimum equity exposure",
        )
        _apply_class_max(
            AssetClass.EQUITY,
            crash_eq_cap,
            "CRASH_REGIME_EQUITY_CAP",
            "Crash regime imposes emergency equity cap",
        )
        _apply_class_max(
            AssetClass.COMMODITY,
            0.05,
            "CRASH_REGIME_COMMODITY_CAP",
            "Crash regime caps cyclical commodity exposure",
        )
        _raise_min_cash(
            min_cash + 0.05,
            "CRASH_REGIME_CASH_FLOOR",
            "Crash regime raises minimum cash reserve",
        )
        _raise_min_liquid(
            min_liquid + 0.15,
            "CRASH_REGIME_LIQUIDITY_FLOOR",
            "Crash regime raises high-liquidity reserve floor",
        )
        _lower_vol_ceiling(
            strategic.base_volatility_ceiling * 0.75,
            "CRASH_REGIME_VOL_CEILING",
            "Crash regime lowers portfolio volatility ceiling",
        )
        for inst in inst_tuple:
            if inst.liquidity_tier == LiquidityTier.LOW and inst_max[inst.instrument_id] > 0.0:
                prev_cap = inst_max[inst.instrument_id]
                new_cap = max(inst_min[inst.instrument_id], min(prev_cap, 0.05))
                if new_cap < prev_cap - 1e-12:
                    inst_max[inst.instrument_id] = new_cap
                    overrides.append(RiskOverride(
                        code="CRASH_REGIME_ILLIQUID_CAP",
                        description=f"Crash regime caps low-liquidity instrument {inst.instrument_id}",
                        parameter=f"max_instrument_weights[{inst.instrument_id}]",
                        previous_value=prev_cap,
                        new_value=new_cap,
                    ))
    elif active_regime == MarketRegime.RATE_SHOCK:
        _relax_soft_min_to_level1(
            AssetClass.GOVERNMENT_BOND,
            "RATE_SHOCK_BOND_FLOOR_RELIEF",
            "Rate shock suspends strategic minimum sovereign bond exposure",
        )
        _apply_class_max(
            AssetClass.GOVERNMENT_BOND,
            0.50,
            "RATE_SHOCK_GOV_BOND_CAP",
            "Rate shock trims long-duration sovereign bond capacity",
        )
        _raise_min_cash(
            min_cash + 0.03,
            "RATE_SHOCK_CASH_BUFFER",
            "Rate shock raises cash reserve to benefit from higher short rates",
        )
        _lower_vol_ceiling(
            strategic.base_volatility_ceiling * 0.85,
            "RATE_SHOCK_VOL_CEILING",
            "Rate shock tightens portfolio volatility ceiling",
        )
        for inst in inst_tuple:
            if "LONG" in inst.instrument_id and inst_max[inst.instrument_id] > 0.0:
                prev_cap = inst_max[inst.instrument_id]
                new_cap = max(inst_min[inst.instrument_id], min(prev_cap, 0.10))
                if new_cap < prev_cap - 1e-12:
                    inst_max[inst.instrument_id] = new_cap
                    overrides.append(RiskOverride(
                        code="RATE_SHOCK_DURATION_CAP",
                        description=f"Rate shock caps long-duration instrument {inst.instrument_id}",
                        parameter=f"max_instrument_weights[{inst.instrument_id}]",
                        previous_value=prev_cap,
                        new_value=new_cap,
                    ))

    if current_volatility > strategic.base_volatility_ceiling:
        ratio = strategic.base_volatility_ceiling / max(current_volatility, 1e-8)
        _relax_soft_min_to_level1(
            AssetClass.EQUITY,
            "VOLATILITY_SPIKE_EQUITY_FLOOR_RELIEF",
            f"Elevated volatility ({current_volatility:.2%}) suspends minimum equity weight",
        )
        _apply_class_max(
            AssetClass.EQUITY,
            class_max[AssetClass.EQUITY] * max(0.45, ratio),
            "VOLATILITY_SPIKE_EQUITY_CAP",
            f"Elevated volatility ({current_volatility:.2%}) scales down equity cap",
        )
        _raise_min_cash(
            min_cash + 0.02,
            "VOLATILITY_SPIKE_CASH_BUFFER",
            f"Elevated volatility ({current_volatility:.2%}) increases cash buffer",
        )
        conc_cap = min(l1_single_cap, 0.25)
        for iid in inst_ids:
            if inst_max[iid] > conc_cap:
                prev_cap = inst_max[iid]
                inst_max[iid] = max(inst_min[iid], conc_cap)
                overrides.append(RiskOverride(
                    code="VOLATILITY_CONCENTRATION_CAP",
                    description=f"Elevated volatility tightens single-instrument cap on {iid}",
                    parameter=f"max_instrument_weights[{iid}]",
                    previous_value=prev_cap,
                    new_value=inst_max[iid],
                ))

    # Ensure instrument caps also never exceed their asset class cap, and check Level 1 consistency.
    for inst in inst_tuple:
        iid = inst.instrument_id
        inst_max[iid] = min(inst_max[iid], class_max[inst.asset_class])
        if inst_min[iid] > inst_max[iid] + 1e-9:
            infeasibility.append(
                f"Instrument {iid} minimum weight ({inst_min[iid]:.4f}) exceeds maximum ({inst_max[iid]:.4f})"
            )

    # Ensure CASH class min matches min_cash, and check all asset-class feasibility conditions.
    class_min[AssetClass.CASH] = max(class_min[AssetClass.CASH], min_cash)
    for ac in AssetClass:
        if class_min[ac] > class_max[ac] + 1e-9:
            infeasibility.append(
                f"Asset class {ac.value} minimum weight ({class_min[ac]:.4f}) exceeds maximum ({class_max[ac]:.4f})"
            )
        if ac != AssetClass.CASH:
            ac_capacity = sum(inst_max[inst.instrument_id] for inst in inst_tuple if inst.asset_class == ac)
            if class_min[ac] > ac_capacity + 1e-9:
                infeasibility.append(
                    f"Asset class {ac.value} minimum weight ({class_min[ac]:.4f}) exceeds eligible instrument capacity ({ac_capacity:.4f})"
                )

    total_class_min = sum(class_min.values())
    total_class_max = sum(class_max.values())
    if total_class_min > 1.0 + 1e-9:
        infeasibility.append(f"Sum of asset-class minimum weights ({total_class_min:.4f}) exceeds 1.0")
    if total_class_max < 1.0 - 1e-9:
        infeasibility.append(f"Sum of asset-class maximum weights ({total_class_max:.4f}) is below 1.0")

    total_inst_min = sum(inst_min.values()) + min_cash
    total_inst_max = sum(inst_max.values()) + max_cash
    if total_inst_min > 1.0 + 1e-9:
        infeasibility.append(f"Sum of instrument minimums plus min cash ({total_inst_min:.4f}) exceeds 1.0")
    if total_inst_max < 1.0 - 1e-9:
        infeasibility.append(f"Sum of instrument maximums plus max cash ({total_inst_max:.4f}) is below 1.0")

    # Liquidity capacity check: cash + high-liquidity instruments (capped by class maxes too).
    high_liq_cap_by_class: dict[AssetClass, float] = {ac: 0.0 for ac in AssetClass}
    for inst in inst_tuple:
        if inst.liquidity_tier == LiquidityTier.HIGH:
            high_liq_cap_by_class[inst.asset_class] += inst_max[inst.instrument_id]
    max_liquid_capacity = max_cash + sum(
        min(class_max[ac], high_liq_cap_by_class[ac])
        for ac in AssetClass
        if ac != AssetClass.CASH
    )
    if min_liquid > max_liquid_capacity + 1e-9:
        infeasibility.append(
            f"Minimum liquid weight ({min_liquid:.4f}) exceeds maximum liquid asset capacity ({max_liquid_capacity:.4f})"
        )

    return RiskEnvelope(
        client_id=client.client_id,
        risk_profile=client.risk_profile,
        as_of_day=market_view.as_of_day,
        regime=active_regime,
        instrument_ids=inst_ids,
        min_instrument_weights=inst_min,
        max_instrument_weights=inst_max,
        asset_class_min_weights=class_min,
        asset_class_max_weights=class_max,
        min_cash_weight=min_cash,
        max_cash_weight=max_cash,
        min_liquid_weight=min_liquid,
        max_turnover_weight=float(policy.max_turnover_weight),
        portfolio_volatility_ceiling=vol_ceiling,
        override_reasons=tuple(overrides),
        is_feasible=(len(infeasibility) == 0),
        infeasibility_reasons=tuple(infeasibility),
    )

