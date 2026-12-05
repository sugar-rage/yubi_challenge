from __future__ import annotations

from decimal import Decimal

from src.models.client import ClientProfile
from src.models.instrument import AssetClass, Instrument
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState
from src.models.receipts import Violation

ZERO = Decimal("0")
ONE = Decimal("1")


WEIGHT_CAP_RULES = frozenset({"SINGLE_INSTRUMENT_CONCENTRATION", "ASSET_CLASS_BAND_MAX"})


def portfolio_weights(
    portfolio: PortfolioState,
    instruments: dict[str, Instrument],
    prices: dict[str, Decimal],
) -> tuple[Decimal, dict[str, Decimal], dict[AssetClass, Decimal], Decimal]:
    values: dict[str, Decimal] = {}
    class_values: dict[AssetClass, Decimal] = {asset_class: ZERO for asset_class in AssetClass}
    for holding in portfolio.holdings:
        instrument = instruments[holding.instrument_id]
        value = holding.quantity * prices[holding.instrument_id]
        values[holding.instrument_id] = value
        class_values[instrument.asset_class] += value
    class_values[AssetClass.CASH] += portfolio.cash
    nav = portfolio.cash + sum(values.values(), ZERO)
    if nav <= ZERO:
        return nav, {}, {asset_class: ZERO for asset_class in AssetClass}, ZERO
    instrument_weights = {instrument_id: value / nav for instrument_id, value in values.items()}
    class_weights = {asset_class: value / nav for asset_class, value in class_values.items()}
    liquid_value = portfolio.cash + sum(
        (values[h.instrument_id] for h in portfolio.holdings if instruments[h.instrument_id].liquidity_tier.value == "high"), ZERO
    )
    return nav, instrument_weights, class_weights, liquid_value / nav


def evaluate_portfolio_rules(
    client: ClientProfile,
    policy: PolicyConstraints,
    portfolio: PortfolioState,
    instruments: dict[str, Instrument],
    prices: dict[str, Decimal],
    cap_nav: Decimal | None = None,
) -> tuple[Violation, ...]:
    """Evaluate portfolio-level constraints; trade-specific status checks live in Validator."""
    violations: list[Violation] = []
    nav, instrument_weights, class_weights, liquid_weight = portfolio_weights(portfolio, instruments, prices)
    if nav <= ZERO:
        return (Violation(rule_id="NAV_POSITIVE", message="Portfolio NAV must be positive", actual=nav, limit=ZERO, excess_amount=abs(nav)),)

    cap_denominator = cap_nav if (cap_nav is not None and cap_nav > ZERO) else nav
    use_cap_override = cap_denominator != nav
    class_values: dict[AssetClass, Decimal] = {asset_class: ZERO for asset_class in AssetClass}
    if use_cap_override:
        for holding in portfolio.holdings:
            instrument = instruments[holding.instrument_id]
            class_values[instrument.asset_class] += holding.quantity * prices[holding.instrument_id]
        class_values[AssetClass.CASH] += portfolio.cash

    # Hard client/policy restrictions and suitability apply to existing positions too.
    for holding in portfolio.holdings:
        instrument = instruments[holding.instrument_id]
        if holding.instrument_id in client.restricted_instrument_ids or holding.instrument_id in policy.restricted_instrument_ids:
            violations.append(Violation(
                rule_id="RESTRICTED_INSTRUMENT_HOLDING", message="Portfolio holds a restricted instrument",
                instrument_id=holding.instrument_id, actual=holding.quantity, limit=ZERO, excess_amount=holding.quantity,
            ))
        if instrument.asset_class in client.restricted_asset_classes or instrument.asset_class in policy.restricted_asset_classes:
            violations.append(Violation(
                rule_id="RESTRICTED_ASSET_CLASS_HOLDING", message="Portfolio holds a restricted asset class",
                instrument_id=holding.instrument_id, asset_class=instrument.asset_class.value,
                actual=instrument_weights.get(holding.instrument_id, ZERO), limit=ZERO,
                excess_amount=holding.quantity,
            ))
        if instrument.risk_tier > policy.max_instrument_risk_tier:
            tier_delta = instrument.risk_tier - policy.max_instrument_risk_tier
            violations.append(Violation(
                rule_id="UNSUITABLE_RISK_TIER_HOLDING",
                message=f"Holding exceeds the client's permitted instrument risk tier by {tier_delta}",
                instrument_id=holding.instrument_id, actual=Decimal(instrument.risk_tier),
                limit=Decimal(policy.max_instrument_risk_tier),
                excess_amount=holding.quantity,
            ))
        weight = (
            (holding.quantity * prices[holding.instrument_id]) / cap_denominator
            if use_cap_override
            else instrument_weights.get(holding.instrument_id, ZERO)
        )
        if weight > policy.max_single_instrument_weight:
            violations.append(Violation(
                rule_id="SINGLE_INSTRUMENT_CONCENTRATION", message="Single-instrument concentration exceeds policy",
                instrument_id=holding.instrument_id, actual=weight,
                limit=policy.max_single_instrument_weight,
                excess_amount=weight - policy.max_single_instrument_weight,
            ))

    if portfolio.cash / nav < policy.min_cash_weight:
        actual = portfolio.cash / nav
        violations.append(Violation(
            rule_id="MIN_CASH_WEIGHT", message="Cash weight is below the required floor",
            actual=actual, limit=policy.min_cash_weight, excess_amount=policy.min_cash_weight - actual,
        ))

    if liquid_weight < policy.min_liquid_weight:
        violations.append(Violation(
            rule_id="MIN_LIQUID_WEIGHT", message="Cash plus high-liquidity holdings are below the liquidity floor",
            actual=liquid_weight, limit=policy.min_liquid_weight,
            excess_amount=policy.min_liquid_weight - liquid_weight,
        ))

    bands = {band.asset_class: band for band in policy.asset_class_bands}
    for asset_class, band in bands.items():
        actual = class_weights.get(asset_class, ZERO)
        cap_actual = class_values[asset_class] / cap_denominator if use_cap_override else actual
        if actual < band.minimum_weight:
            violations.append(Violation(
                rule_id="ASSET_CLASS_BAND_MIN", message="Asset-class weight is below its policy band",
                asset_class=asset_class.value, actual=actual, limit=band.minimum_weight,
                excess_amount=band.minimum_weight - actual,
            ))
        elif cap_actual > band.maximum_weight:
            violations.append(Violation(
                rule_id="ASSET_CLASS_BAND_MAX", message="Asset-class weight exceeds its policy band",
                asset_class=asset_class.value, actual=cap_actual, limit=band.maximum_weight,
                excess_amount=cap_actual - band.maximum_weight,
            ))
    return tuple(violations)


def _violation_key(v: Violation) -> tuple[str, str, str]:
    return (v.rule_id, v.instrument_id or "", v.asset_class or "")


def _classify_new_violation(
    current: Violation,
    cap_post_map: dict[tuple[str, str, str], Violation],
    has_cap_baseline: bool,
) -> Violation:
    k = _violation_key(current)
    is_fee_induced_cap = has_cap_baseline and k[0] in WEIGHT_CAP_RULES and k not in cap_post_map
    classification = "EXECUTION_COST" if is_fee_induced_cap else "NEW"
    message = (
        f"Execution costs induce new breach: {current.rule_id}"
        if is_fee_induced_cap
        else f"Trade introduces new breach: {current.rule_id}"
    )
    return Violation(
        rule_id=current.rule_id,
        classification=classification,
        message=message,
        instrument_id=current.instrument_id,
        asset_class=current.asset_class,
        actual=current.actual,
        limit=current.limit,
        excess_amount=current.excess_amount,
    )


def compare_pre_post_violations(
    pre: tuple[Violation, ...],
    post: tuple[Violation, ...],
    *,
    post_at_pre_nav: tuple[Violation, ...] | None = None,
) -> tuple[bool, tuple[Violation, ...]]:
    """Permit remediation only when no breach is new/worsened and at least one improves."""
    pre_map = {_violation_key(v): v for v in pre}
    post_map = {_violation_key(v): v for v in post}
    has_cap_baseline = post_at_pre_nav is not None
    cap_post_map = {_violation_key(v): v for v in post_at_pre_nav} if has_cap_baseline else post_map

    violations: list[Violation] = []
    strictly_reduced = False

    if not pre:
        for current in post_map.values():
            violations.append(_classify_new_violation(current, cap_post_map, has_cap_baseline))
        if post:
            return False, tuple(violations or post)
        return True, ()

    # Always enforce actual post-fee hard limits for newly created breaches (prior is None),
    # even when other passive breaches already exist.
    for k, current in post_map.items():
        prior = pre_map.get(k)
        if prior is None:
            violations.append(_classify_new_violation(current, cap_post_map, has_cap_baseline))
            continue

        if has_cap_baseline and k[0] in WEIGHT_CAP_RULES:
            cap_current = cap_post_map.get(k)
            if cap_current is not None and cap_current.excess_amount > prior.excess_amount:
                violations.append(Violation(
                    rule_id=cap_current.rule_id, classification="WORSENED",
                    message=f"Trade worsens existing breach: {cap_current.rule_id}",
                    instrument_id=cap_current.instrument_id, asset_class=cap_current.asset_class,
                    actual=cap_current.actual, limit=cap_current.limit,
                    excess_amount=cap_current.excess_amount - prior.excess_amount,
                ))
            elif current.excess_amount < prior.excess_amount:
                strictly_reduced = True
            continue

        if current.excess_amount > prior.excess_amount:
            violations.append(Violation(
                rule_id=current.rule_id, classification="WORSENED",
                message=f"Trade worsens existing breach: {current.rule_id}",
                instrument_id=current.instrument_id, asset_class=current.asset_class,
                actual=current.actual, limit=current.limit,
                excess_amount=current.excess_amount - prior.excess_amount,
            ))
        elif current.excess_amount < prior.excess_amount:
            strictly_reduced = True

    # A pre-existing violation that disappears in the true post-trade state is a strict reduction.
    if any(k not in post_map for k in pre_map):
        strictly_reduced = True
    if not strictly_reduced and not violations:
        violations.append(Violation(
            rule_id="NO_BREACH_REDUCTION", message="Batch does not reduce any pre-existing passive breach",
            excess_amount=ZERO,
        ))
    return not violations, tuple(violations)


def unresolved_passive_violations(
    pre: tuple[Violation, ...],
    post: tuple[Violation, ...],
) -> tuple[Violation, ...]:
    """Return only pre-existing passive breaches that remain unresolved post-trade."""
    pre_keys = {_violation_key(v) for v in pre}
    unresolved: list[Violation] = []
    for violation in post:
        if _violation_key(violation) not in pre_keys:
            raise ValueError(
                f"Post-trade violation {violation.rule_id} was not a pre-existing passive breach"
            )
        unresolved.append(violation.model_copy(update={"classification": "UNRESOLVED_PASSIVE"}))
    return tuple(unresolved)
