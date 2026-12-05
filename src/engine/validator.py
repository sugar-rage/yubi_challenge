from __future__ import annotations

import hashlib
import json
from decimal import Decimal

from src.engine.costs import ExecutionCostModel
from src.engine.rules import (
    compare_pre_post_violations,
    evaluate_portfolio_rules,
    unresolved_passive_violations,
)
from src.models.client import ClientProfile
from src.models.instrument import Instrument, InstrumentStatus
from src.models.orders import OrderBatch, OrderSide
from src.models.policy import PolicyConstraints
from src.models.portfolio import Holding, PortfolioState, PriceBook
from src.models.receipts import EstimatedCosts, ValidationReceipt, Violation

ZERO = Decimal("0")

PRE_COST_BLOCKING_RULES = frozenset({
    "EMPTY_ORDER_BATCH",
    "DUPLICATE_INSTRUMENT_ID",
    "INVALID_PORTFOLIO_STATE",
    "MISSING_EXISTING_POSITION_DATA",
    "INVALID_MARKET_PRICE",
    "NAV_POSITIVE",
    "INVALID_ORDER_INSTRUMENT_ID",
    "INVALID_ORDER_SIDE",
    "INVALID_ORDER_QUANTITY",
    "INVALID_ORDER_PRICE",
    "CONFLICTING_ORDER_SIDES",
    "DUPLICATE_ORDER_INSTRUMENT",
    "UNKNOWN_INSTRUMENT",
    "MISSING_MARKET_PRICE",
})


def _is_finite_decimal(value: object) -> bool:
    return isinstance(value, Decimal) and value.is_finite()


def _is_positive_finite_decimal(value: object) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value > ZERO


def _is_nonnegative_finite_decimal(value: object) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value >= ZERO


def validate_estimated_costs(batch: OrderBatch, estimated_costs: EstimatedCosts) -> str | None:
    """Verify every OrderCost item matches its corresponding Order and total_cost sums exactly."""
    cost_by_order = estimated_costs.items
    if len(cost_by_order) != len(batch.orders):
        return "Cost estimates count does not match the order batch"
    for order, item in zip(batch.orders, cost_by_order):
        if item.instrument_id != order.instrument_id:
            return f"Cost item instrument_id mismatch: expected {order.instrument_id}, got {item.instrument_id}"
        expected_side = order.side.value if isinstance(order.side, OrderSide) else str(order.side)
        if item.side != expected_side:
            return f"Cost item side mismatch for {order.instrument_id}: expected {expected_side}, got {item.side}"
        if item.quantity != order.quantity:
            return f"Cost item quantity mismatch for {order.instrument_id}: expected {order.quantity}, got {item.quantity}"
        expected_notional = order.quantity * order.reference_price
        if item.notional != expected_notional:
            return f"Cost item notional mismatch for {order.instrument_id}: expected {expected_notional}, got {item.notional}"
        if item.commission < ZERO or item.spread < ZERO or item.slippage < ZERO:
            return f"Negative cost component for {order.instrument_id}"
        if item.total_cost != item.commission + item.spread + item.slippage:
            return f"Cost item total_cost mismatch for {order.instrument_id}"
    expected_total = sum((item.total_cost for item in cost_by_order), ZERO)
    if estimated_costs.total_cost != expected_total:
        return f"EstimatedCosts total_cost mismatch: expected {expected_total}, got {estimated_costs.total_cost}"
    return None


def _decimal_string(value: object) -> str:
    if not isinstance(value, Decimal):
        return str(value)
    if not value.is_finite():
        return str(value)
    if value == ZERO:
        return "0"
    return format(value.normalize(), "f")


def _canonical_payload(
    client_id: str,
    portfolio_version: int,
    policy_version: str,
    batch: OrderBatch,
    estimated_costs: EstimatedCosts,
) -> bytes:
    payload = {
        "client_id": client_id,
        "portfolio_version": portfolio_version,
        "policy_version": policy_version,
        "batch_policy_version": batch.policy_version,
        "batch_base_portfolio_version": batch.base_portfolio_version,
        "batch_id": batch.batch_id,
        "price_book_day": batch.price_book_day,
        "orders": [
            {
                "instrument_id": order.instrument_id,
                "side": order.side.value if isinstance(order.side, OrderSide) else str(order.side),
                "quantity": _decimal_string(order.quantity),
                "reference_price": _decimal_string(order.reference_price),
            }
            for order in batch.orders
        ],
        "estimated_costs": {
            "items": [
                {
                    "instrument_id": item.instrument_id,
                    "side": item.side,
                    "quantity": _decimal_string(item.quantity),
                    "notional": _decimal_string(item.notional),
                    "commission": _decimal_string(item.commission),
                    "spread": _decimal_string(item.spread),
                    "slippage": _decimal_string(item.slippage),
                    "total_cost": _decimal_string(item.total_cost),
                }
                for item in estimated_costs.items
            ],
            "total_cost": _decimal_string(estimated_costs.total_cost),
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def receipt_digest(
    client_id: str,
    portfolio_version: int,
    policy_version: str,
    batch: OrderBatch,
    estimated_costs: EstimatedCosts,
) -> str:
    return hashlib.sha256(
        _canonical_payload(client_id, portfolio_version, policy_version, batch, estimated_costs)
    ).hexdigest()


class Validator:
    def __init__(self, cost_model: ExecutionCostModel | None = None):
        self.cost_model = cost_model or ExecutionCostModel()
        # In-process receipt registry ensures Ledger only accepts receipts actually
        # issued by this Validator instance. SHA-256 binds receipt contents; the
        # registry is the local capability check (not a remote security boundary).
        self._issued_receipts: dict[str, ValidationReceipt] = {}

    def issued_by_this_validator(self, receipt: ValidationReceipt) -> bool:
        return self._issued_receipts.get(receipt.receipt_id) == receipt

    def consume_receipt(self, receipt: ValidationReceipt) -> None:
        self._issued_receipts.pop(receipt.receipt_id, None)

    def validate(
        self,
        batch: OrderBatch,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: tuple[Instrument, ...] | list[Instrument],
        price_book: PriceBook,
    ) -> ValidationReceipt:
        instrument_map = {instrument.instrument_id: instrument for instrument in instruments}
        price_map = price_book.price_map()
        violations: list[Violation] = []
        if len(instrument_map) != len(instruments):
            violations.append(Violation(rule_id="DUPLICATE_INSTRUMENT_ID", message="Instrument catalog contains duplicate instrument IDs"))
        unresolved_passive_breaches: tuple[Violation, ...] = ()

        if batch.client_id != client.client_id or portfolio.client_id != client.client_id:
            violations.append(Violation(rule_id="CLIENT_ID_MISMATCH", message="Batch, profile and portfolio client IDs must match"))
        if policy.client_id != client.client_id:
            violations.append(Violation(rule_id="POLICY_CLIENT_MISMATCH", message="Policy does not belong to this client"))
        if policy.max_instrument_risk_tier > client.max_suitable_risk_tier:
            violations.append(Violation(
                rule_id="POLICY_EXCEEDS_CLIENT_SUITABILITY",
                message="Policy risk-tier ceiling is more permissive than the client's risk profile allows",
                actual=Decimal(policy.max_instrument_risk_tier),
                limit=Decimal(client.max_suitable_risk_tier),
                excess_amount=Decimal(policy.max_instrument_risk_tier - client.max_suitable_risk_tier),
            ))
        if batch.base_portfolio_version != portfolio.version:
            violations.append(Violation(rule_id="STALE_PORTFOLIO_VERSION", message="Order batch references a stale portfolio version"))
        if batch.policy_version != policy.policy_version:
            violations.append(Violation(rule_id="STALE_POLICY_VERSION", message="Order batch references a stale policy version"))
        if batch.price_book_day != price_book.as_of_day:
            violations.append(Violation(rule_id="STALE_PRICE_BOOK", message="Order batch and PriceBook dates do not match"))

        portfolio_valid = _is_nonnegative_finite_decimal(portfolio.cash)
        if not portfolio_valid:
            violations.append(Violation(rule_id="INVALID_PORTFOLIO_STATE", message="Portfolio cash must be finite and non-negative"))

        seen_holdings: set[str] = set()
        for holding in portfolio.holdings:
            if not isinstance(holding.instrument_id, str) or not holding.instrument_id.strip():
                portfolio_valid = False
                violations.append(Violation(rule_id="INVALID_PORTFOLIO_STATE", message="Holding instrument_id must be non-empty"))
                continue
            if holding.instrument_id in seen_holdings:
                portfolio_valid = False
                violations.append(Violation(rule_id="INVALID_PORTFOLIO_STATE", message="Portfolio contains duplicate holdings", instrument_id=holding.instrument_id))
            seen_holdings.add(holding.instrument_id)
            if not _is_nonnegative_finite_decimal(holding.quantity):
                portfolio_valid = False
                violations.append(Violation(rule_id="INVALID_PORTFOLIO_STATE", message="Holding quantity must be finite and non-negative", instrument_id=holding.instrument_id))
            if holding.instrument_id not in instrument_map or holding.instrument_id not in price_map:
                violations.append(Violation(
                    rule_id="MISSING_EXISTING_POSITION_DATA", message="Existing holding has no instrument definition or current price",
                    instrument_id=holding.instrument_id,
                ))
            elif not _is_positive_finite_decimal(price_map[holding.instrument_id]):
                violations.append(Violation(
                    rule_id="INVALID_MARKET_PRICE", message="Existing holding has a non-finite or non-positive market price",
                    instrument_id=holding.instrument_id,
                ))

        if not batch.orders:
            violations.append(Violation(rule_id="EMPTY_ORDER_BATCH", message="OrderBatch must contain at least one order"))

        # Pre-cost order validation: reject malformed orders, duplicates, unknown instruments,
        # and missing/invalid market prices before cost estimation.
        sides_by_instrument: dict[str, list[OrderSide | object]] = {}
        for order in batch.orders:
            valid_id = isinstance(order.instrument_id, str) and bool(order.instrument_id.strip())
            if not valid_id:
                violations.append(Violation(rule_id="INVALID_ORDER_INSTRUMENT_ID", message="Order instrument_id must be a non-empty string"))
                continue
            sides_by_instrument.setdefault(order.instrument_id, []).append(order.side)

            valid_side = isinstance(order.side, OrderSide)
            if not valid_side:
                violations.append(Violation(rule_id="INVALID_ORDER_SIDE", message="Order side must be 'buy' or 'sell'", instrument_id=order.instrument_id))

            valid_qty = _is_positive_finite_decimal(order.quantity)
            if not valid_qty:
                violations.append(Violation(rule_id="INVALID_ORDER_QUANTITY", message="Order quantity must be finite and strictly positive", instrument_id=order.instrument_id))

            valid_ref_price = _is_positive_finite_decimal(order.reference_price)
            if not valid_ref_price:
                violations.append(Violation(rule_id="INVALID_ORDER_PRICE", message="Order reference price must be finite and strictly positive", instrument_id=order.instrument_id))

            instrument = instrument_map.get(order.instrument_id)
            if instrument is None:
                violations.append(Violation(rule_id="UNKNOWN_INSTRUMENT", message="Order references an unknown instrument", instrument_id=order.instrument_id))
                continue
            if order.instrument_id not in price_map:
                violations.append(Violation(rule_id="MISSING_MARKET_PRICE", message="Order instrument has no current market price", instrument_id=order.instrument_id))
                continue
            market_price = price_map[order.instrument_id]
            if not _is_positive_finite_decimal(market_price):
                violations.append(Violation(rule_id="INVALID_MARKET_PRICE", message="Order instrument market price must be finite and strictly positive", instrument_id=order.instrument_id))
                continue

            if valid_qty and valid_ref_price:
                if order.reference_price != market_price:
                    violations.append(Violation(rule_id="STALE_ORDER_PRICE", message="Order reference price does not match the current PriceBook", instrument_id=order.instrument_id, actual=order.reference_price, limit=market_price, excess_amount=abs(order.reference_price - market_price)))
                if order.quantity * order.reference_price < policy.minimum_trade_notional:
                    violations.append(Violation(rule_id="MINIMUM_TRADE_NOTIONAL", message="Order is below the minimum trade notional", instrument_id=order.instrument_id, actual=order.quantity * order.reference_price, limit=policy.minimum_trade_notional, excess_amount=policy.minimum_trade_notional - order.quantity * order.reference_price))
            if instrument.status != InstrumentStatus.ACTIVE:
                violations.append(Violation(rule_id="INSTRUMENT_NOT_TRADEABLE", message="Instrument is halted or suspended", instrument_id=order.instrument_id))
            if valid_side and order.side == OrderSide.BUY:
                if order.instrument_id in client.restricted_instrument_ids or order.instrument_id in policy.restricted_instrument_ids:
                    violations.append(Violation(rule_id="RESTRICTED_INSTRUMENT", message="Client is prohibited from buying this instrument; sells to reduce an existing position remain eligible", instrument_id=order.instrument_id))
                if instrument.asset_class in client.restricted_asset_classes or instrument.asset_class in policy.restricted_asset_classes:
                    violations.append(Violation(rule_id="RESTRICTED_ASSET_CLASS", message="Client is prohibited from buying this asset class; sells to reduce an existing position remain eligible", instrument_id=order.instrument_id, asset_class=instrument.asset_class.value))
                if instrument.risk_tier > policy.max_instrument_risk_tier:
                    violations.append(Violation(rule_id="UNSUITABLE_INSTRUMENT", message="Instrument risk tier exceeds the client's suitability limit", instrument_id=order.instrument_id, actual=Decimal(instrument.risk_tier), limit=Decimal(policy.max_instrument_risk_tier), excess_amount=Decimal(instrument.risk_tier - policy.max_instrument_risk_tier)))

        for instrument_id, sides in sides_by_instrument.items():
            if len(sides) > 1:
                if len(set(sides)) > 1:
                    violations.append(Violation(rule_id="CONFLICTING_ORDER_SIDES", message="Buy and sell orders for the same instrument must be netted before validation", instrument_id=instrument_id))
                else:
                    violations.append(Violation(rule_id="DUPLICATE_ORDER_INSTRUMENT", message="Batch must contain at most one net order per instrument", instrument_id=instrument_id))

        can_compute_nav = (
            portfolio_valid
            and all(
                h.instrument_id in instrument_map
                and h.instrument_id in price_map
                and _is_positive_finite_decimal(price_map[h.instrument_id])
                for h in portfolio.holdings
            )
        )
        pre_nav = portfolio.market_value(price_map) if can_compute_nav else ZERO
        if can_compute_nav and pre_nav <= ZERO:
            violations.append(Violation(rule_id="NAV_POSITIVE", message="Portfolio NAV must be positive", actual=pre_nav, limit=ZERO, excess_amount=abs(pre_nav)))

        has_pre_cost_blocker = any(v.rule_id in PRE_COST_BLOCKING_RULES for v in violations)
        if not has_pre_cost_blocker and pre_nav > ZERO:
            estimated_costs = self.cost_model.estimate(batch, instrument_map, pre_nav)
            projected_cash, projected_holdings, projection_violations = self._project_batch(batch, portfolio, estimated_costs, instrument_map)
            violations.extend(projection_violations)
        else:
            estimated_costs = EstimatedCosts(items=(), total_cost=ZERO)
            projected_cash = portfolio.cash if _is_nonnegative_finite_decimal(portfolio.cash) else ZERO
            projected_holdings = (
                {h.instrument_id: h.quantity for h in portfolio.holdings if _is_nonnegative_finite_decimal(h.quantity)}
                if portfolio_valid
                else {}
            )
            projection_violations = []

        if not has_pre_cost_blocker and pre_nav > ZERO and not projection_violations:
            projected = PortfolioState(
                client_id=portfolio.client_id,
                version=portfolio.version,
                cash=projected_cash,
                holdings=tuple(Holding(instrument_id=k, quantity=v) for k, v in sorted(projected_holdings.items()) if v > ZERO),
            )
            post_violations = evaluate_portfolio_rules(client, policy, projected, instrument_map, price_map)
            post_at_pre_nav = evaluate_portfolio_rules(client, policy, projected, instrument_map, price_map, cap_nav=pre_nav)
            pre_violations = evaluate_portfolio_rules(client, policy, portfolio, instrument_map, price_map)
            allowed, comparison_violations = compare_pre_post_violations(
                pre_violations, post_violations, post_at_pre_nav=post_at_pre_nav
            )
            if not allowed:
                violations.extend(comparison_violations)
            else:
                unresolved_passive_breaches = unresolved_passive_violations(pre_violations, post_violations)

            # A policy breach already present may be remediated, but no newly executed batch
            # may create a breach or worsen a pre-existing one.
            turnover = sum((order.quantity * order.reference_price for order in batch.orders), ZERO) / (Decimal("2") * pre_nav)
            if turnover > policy.max_turnover_weight:
                violations.append(Violation(rule_id="TURNOVER_LIMIT", message="Order batch exceeds maximum one-way turnover", actual=turnover, limit=policy.max_turnover_weight, excess_amount=turnover-policy.max_turnover_weight))

        if pre_nav > ZERO and estimated_costs.total_cost >= pre_nav:
            violations.append(Violation(rule_id="COSTS_EXCEED_NAV", message="Estimated transaction costs are greater than or equal to portfolio NAV", actual=estimated_costs.total_cost, limit=pre_nav, excess_amount=estimated_costs.total_cost-pre_nav))

        receipt_pre_nav = pre_nav if _is_finite_decimal(pre_nav) else ZERO
        receipt_projected_nav = receipt_pre_nav - estimated_costs.total_cost
        digest = receipt_digest(client.client_id, portfolio.version, policy.policy_version, batch, estimated_costs)
        receipt_id = hashlib.sha256(("receipt:" + digest).encode("utf-8")).hexdigest()[:32]
        receipt = ValidationReceipt(
            receipt_id=receipt_id, batch_id=batch.batch_id, client_id=client.client_id,
            portfolio_version=portfolio.version, policy_version=policy.policy_version,
            digest=digest, approved=(len(violations) == 0), estimated_costs=estimated_costs,
            violations=tuple(violations), unresolved_passive_breaches=unresolved_passive_breaches,
            projected_cash=projected_cash,
            projected_holdings=tuple(sorted((k, v) for k, v in projected_holdings.items() if _is_positive_finite_decimal(v))),
            pre_trade_nav=receipt_pre_nav,
            projected_nav=receipt_projected_nav,
        )
        if receipt.approved:
            self._issued_receipts[receipt.receipt_id] = receipt
        return receipt

    @staticmethod
    def _project_batch(
        batch: OrderBatch,
        portfolio: PortfolioState,
        estimated_costs: EstimatedCosts,
        instruments: dict[str, Instrument],
    ) -> tuple[Decimal, dict[str, Decimal], list[Violation]]:
        quantities = portfolio.quantity_map()
        cash = portfolio.cash
        violations: list[Violation] = []
        cost_mismatch = validate_estimated_costs(batch, estimated_costs)
        if cost_mismatch is not None:
            return cash, quantities, [Violation(rule_id="COST_ESTIMATE_MISMATCH", message=cost_mismatch)]
        cost_by_order = list(estimated_costs.items)

        # Atomic netting: process all sells first to release proceeds before sizing buys.
        indexed = list(enumerate(batch.orders))
        ordered = sorted(indexed, key=lambda pair: (pair[1].side != OrderSide.SELL, pair[0]))
        for original_index, order in ordered:
            instrument = instruments.get(order.instrument_id)
            if instrument is None:
                continue
            cost = cost_by_order[original_index]
            notional = order.quantity * order.reference_price
            if order.side == OrderSide.SELL:
                available = quantities.get(order.instrument_id, ZERO)
                if order.quantity > available:
                    violations.append(Violation(rule_id="INSUFFICIENT_POSITION", message="Sell quantity exceeds available units", instrument_id=order.instrument_id, actual=order.quantity, limit=available, excess_amount=order.quantity-available))
                    continue
                quantities[order.instrument_id] = available - order.quantity
                cash += notional - cost.total_cost
            else:
                quantities[order.instrument_id] = quantities.get(order.instrument_id, ZERO) + order.quantity
                cash -= notional + cost.total_cost

        if cash < ZERO:
            violations.append(Violation(rule_id="INSUFFICIENT_CASH", message="Batch would create negative cash after estimated costs", actual=cash, limit=ZERO, excess_amount=abs(cash)))
        return cash, quantities, violations
