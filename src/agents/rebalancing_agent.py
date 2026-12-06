from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from typing import Sequence

from src.agents.market_agent import MarketResearchOutput
from src.agents.portfolio_agent import PortfolioConstructionOutput
from src.agents.risk_agent import RiskAssessmentOutput
from src.engine.costs import ExecutionCostModel
from src.models.agents import (
    StructuredViolation,
    TradeIntent,
    TradeIntentItem,
    TradeIntentStatus,
)
from src.models.client import ClientProfile
from src.models.instrument import AssetClass, Instrument, LiquidityTier
from src.models.orders import Order, OrderBatch, OrderSide
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState

ZERO = Decimal("0")
QTY_QUANTUM = Decimal("0.01")


def _quantize_qty(value: Decimal) -> Decimal:
    return value.quantize(QTY_QUANTUM, rounding=ROUND_DOWN)


class RebalancingAgent:
    """Converts target weights into netted, cost-aware TradeIntents and handles bounded retries."""

    def __init__(
        self,
        cost_model: ExecutionCostModel | None = None,
        min_drift_band: float = 0.005,
        proactive_turnover_cap: bool = True,
    ) -> None:
        self.cost_model = cost_model or ExecutionCostModel()
        self.min_drift_band = float(min_drift_band)
        self.proactive_turnover_cap = bool(proactive_turnover_cap)

    def _estimate_batch_cost(
        self,
        items: Sequence[TradeIntentItem],
        client_id: str,
        portfolio: PortfolioState,
        policy: PolicyConstraints,
        decision_day: int,
        instrument_map: dict[str, Instrument],
        nav: Decimal,
    ) -> Decimal:
        if not items:
            return ZERO
        batch = OrderBatch(
            batch_id=f"PRECHECK-{client_id}-{decision_day}",
            client_id=client_id,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            price_book_day=decision_day,
            orders=tuple(
                Order(
                    instrument_id=it.instrument_id,
                    side=it.side,
                    quantity=it.quantity,
                    reference_price=it.reference_price,
                )
                for it in items
            ),
        )
        return self.cost_model.estimate(batch, instrument_map, nav).total_cost

    def _finalize_items(
        self,
        raw_items: list[TradeIntentItem],
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instrument_map: dict[str, Instrument],
        nav: Decimal,
        decision_day: int,
        *,
        apply_turnover_cap: bool,
    ) -> tuple[TradeIntentItem, ...]:
        """Deduplicate/net, enforce dust threshold, cash floor, and turnover budget."""
        held_qty = portfolio.quantity_map()
        by_id: dict[str, TradeIntentItem] = {}
        for item in raw_items:
            inst = instrument_map.get(item.instrument_id)
            if inst is None or not inst.is_tradeable:
                continue
            qty = _quantize_qty(item.quantity)
            if item.side == OrderSide.SELL:
                qty = min(qty, _quantize_qty(held_qty.get(item.instrument_id, ZERO)))
            if qty <= ZERO or qty * item.reference_price < policy.minimum_trade_notional:
                continue
            by_id[item.instrument_id] = item.model_copy(update={"quantity": qty})

        items = sorted(by_id.values(), key=lambda it: (it.side != OrderSide.SELL, it.instrument_id))
        if not items:
            return ()

        # Enforce turnover budget if requested (keeping remediation sells prioritized).
        if apply_turnover_cap:
            max_gross = Decimal("2") * nav * policy.max_turnover_weight * Decimal("0.96")
            gross = sum((it.quantity * it.reference_price for it in items), ZERO)
            if gross > max_gross and max_gross > ZERO:
                remediation_sells = [it for it in items if it.side == OrderSide.SELL and it.reason == "remediation"]
                other_items = [it for it in items if not (it.side == OrderSide.SELL and it.reason == "remediation")]
                rem_gross = sum((it.quantity * it.reference_price for it in remediation_sells), ZERO)

                if rem_gross >= max_gross:
                    scale = max_gross / rem_gross
                    scaled: list[TradeIntentItem] = []
                    for it in remediation_sells:
                        q = _quantize_qty(it.quantity * scale)
                        if q > ZERO and q * it.reference_price >= policy.minimum_trade_notional:
                            scaled.append(it.model_copy(update={"quantity": q}))
                    items = scaled
                else:
                    remaining_budget = max_gross - rem_gross
                    other_gross = sum((it.quantity * it.reference_price for it in other_items), ZERO)
                    scaled = list(remediation_sells)
                    if other_gross > ZERO:
                        scale = min(Decimal("1"), remaining_budget / other_gross)
                        for it in other_items:
                            q = _quantize_qty(it.quantity * scale)
                            if q > ZERO and q * it.reference_price >= policy.minimum_trade_notional:
                                scaled.append(it.model_copy(update={"quantity": q}))
                    items = sorted(scaled, key=lambda it: (it.side != OrderSide.SELL, it.instrument_id))

        if not items:
            return ()

        # Ensure projected cash after estimated costs respects cash floor (trim buys if needed).
        sells = [it for it in items if it.side == OrderSide.SELL]
        buys = [it for it in items if it.side == OrderSide.BUY]
        if buys:
            total_cost = self._estimate_batch_cost(
                items, client.client_id, portfolio, policy, decision_day, instrument_map, nav
            )
            sell_proceeds = sum((it.quantity * it.reference_price for it in sells), ZERO)
            buy_notional = sum((it.quantity * it.reference_price for it in buys), ZERO)
            # Keep a small buffer (1% of min_cash or $1) above min_cash_weight * nav for next-day price drift.
            min_cash_dollars = (nav - total_cost) * policy.min_cash_weight
            available_for_buys = portfolio.cash + sell_proceeds - total_cost - min_cash_dollars
            if buy_notional > available_for_buys:
                if available_for_buys <= ZERO:
                    buys = []
                else:
                    scale = (available_for_buys / buy_notional) * Decimal("0.98")
                    trimmed_buys: list[TradeIntentItem] = []
                    for it in buys:
                        q = _quantize_qty(it.quantity * scale)
                        if q > ZERO and q * it.reference_price >= policy.minimum_trade_notional:
                            trimmed_buys.append(it.model_copy(update={"quantity": q}))
                    buys = trimmed_buys
            items = sorted(sells + buys, key=lambda it: (it.side != OrderSide.SELL, it.instrument_id))

        return tuple(items)

    def build_initial_intent(
        self,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: Sequence[Instrument],
        market_research: MarketResearchOutput,
        risk_assessment: RiskAssessmentOutput,
        construction: PortfolioConstructionOutput,
    ) -> TradeIntent:
        snapshot = market_research.snapshot
        if not construction.is_feasible:
            return TradeIntent(
                client_id=client.client_id,
                decision_day=snapshot.decision_day,
                execution_day=snapshot.execution_day,
                base_portfolio_version=portfolio.version,
                policy_version=policy.policy_version,
                status=TradeIntentStatus.ESCALATED,
                is_remediation_only=False,
                orders=(),
                target_weights=risk_assessment.current_weights,
                target_cash_weight=risk_assessment.current_cash_weight,
                rationale="Allocation infeasible under RiskEnvelope; escalating without trades",
            )

        inst_map = {inst.instrument_id: inst for inst in instruments}
        prices = snapshot.closing_prices
        nav = risk_assessment.portfolio_nav
        held_qty = portfolio.quantity_map()

        breached_ids = {
            v.instrument_id for v in risk_assessment.passive_breaches if v.instrument_id is not None
        }
        breached_classes = {
            v.asset_class for v in risk_assessment.passive_breaches if v.asset_class is not None
        }
        restricted_ids = client.restricted_instrument_ids | policy.restricted_instrument_ids
        restricted_classes = client.restricted_asset_classes | policy.restricted_asset_classes
        max_tier = min(client.max_suitable_risk_tier, policy.max_instrument_risk_tier)

        raw_items: list[TradeIntentItem] = []
        for inst in instruments:
            iid = inst.instrument_id
            if not inst.is_tradeable:
                continue
            cur_w = risk_assessment.current_weights.get(iid, 0.0)
            tgt_w = construction.target_weights.get(iid, 0.0)
            diff_w = tgt_w - cur_w

            is_remediation = (
                iid in breached_ids
                or inst.asset_class.value in breached_classes
                or iid in restricted_ids
                or inst.asset_class in restricted_classes
                or inst.risk_tier > max_tier
            )
            if not is_remediation and abs(diff_w) < self.min_drift_band:
                continue

            price = prices[iid]
            if diff_w < 0.0:
                cur_q = held_qty.get(iid, ZERO)
                sell_q = _quantize_qty(Decimal(str(-diff_w)) * nav / price)
                if tgt_w <= 1e-6:
                    sell_q = cur_q
                sell_q = min(sell_q, cur_q)
                if sell_q > ZERO:
                    raw_items.append(
                        TradeIntentItem(
                            instrument_id=iid,
                            side=OrderSide.SELL,
                            quantity=sell_q,
                            reference_price=price,
                            reason="remediation" if is_remediation else "rebalance",
                        )
                    )
            elif diff_w > 0.0:
                if iid in restricted_ids or inst.asset_class in restricted_classes or inst.risk_tier > max_tier:
                    continue
                buy_q = _quantize_qty(Decimal(str(diff_w)) * nav / price)
                if buy_q > ZERO:
                    raw_items.append(
                        TradeIntentItem(
                            instrument_id=iid,
                            side=OrderSide.BUY,
                            quantity=buy_q,
                            reference_price=price,
                            reason="rebalance",
                        )
                    )

        final_items = self._finalize_items(
            raw_items,
            client,
            policy,
            portfolio,
            inst_map,
            nav,
            snapshot.decision_day,
            apply_turnover_cap=self.proactive_turnover_cap,
        )
        status = TradeIntentStatus.PROPOSED if final_items else TradeIntentStatus.NO_OP
        rationale = (
            f"Proposed {len(final_items)} netted order(s) from verified target allocation"
            if final_items
            else "All allocation deltas within drift/dust bands; no trades required"
        )
        return TradeIntent(
            client_id=client.client_id,
            decision_day=snapshot.decision_day,
            execution_day=snapshot.execution_day,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            status=status,
            is_remediation_only=False,
            orders=final_items,
            target_weights=construction.target_weights,
            target_cash_weight=construction.target_cash_weight,
            rationale=rationale,
        )

    def adjust_from_violations(
        self,
        previous_intent: TradeIntent,
        violations: Sequence[StructuredViolation],
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: Sequence[Instrument],
        market_research: MarketResearchOutput,
        risk_assessment: RiskAssessmentOutput,
    ) -> TradeIntent:
        """Retry 1: Deterministically trim or drop orders directly guided by compliance violations."""
        inst_map = {inst.instrument_id: inst for inst in instruments}
        nav = risk_assessment.portfolio_nav
        snapshot = market_research.snapshot

        # Work with mutable map keyed by instrument_id
        order_map: dict[str, TradeIntentItem] = {it.instrument_id: it for it in previous_intent.orders}

        for v in violations:
            rid = v.rule_id
            if rid in {
                "UNSUITABLE_INSTRUMENT",
                "RESTRICTED_INSTRUMENT",
                "RESTRICTED_ASSET_CLASS",
                "INSTRUMENT_NOT_TRADEABLE",
                "UNKNOWN_INSTRUMENT",
                "MISSING_MARKET_PRICE",
                "MINIMUM_TRADE_NOTIONAL",
            }:
                if v.instrument_id and v.instrument_id in order_map:
                    if rid == "MINIMUM_TRADE_NOTIONAL" or order_map[v.instrument_id].side == OrderSide.BUY or rid == "INSTRUMENT_NOT_TRADEABLE":
                        order_map.pop(v.instrument_id, None)
            elif rid == "SINGLE_INSTRUMENT_CONCENTRATION":
                if v.instrument_id and v.instrument_id in order_map and order_map[v.instrument_id].side == OrderSide.BUY:
                    item = order_map[v.instrument_id]
                    excess_val = max(ZERO, v.excess_amount * nav)
                    trim_q = _quantize_qty((excess_val / item.reference_price) * Decimal("1.05")) + QTY_QUANTUM
                    new_q = item.quantity - trim_q
                    if new_q > ZERO and new_q * item.reference_price >= policy.minimum_trade_notional:
                        order_map[v.instrument_id] = item.model_copy(update={"quantity": new_q})
                    else:
                        order_map.pop(v.instrument_id, None)
            elif rid == "ASSET_CLASS_BAND_MAX":
                for iid, item in list(order_map.items()):
                    if item.side == OrderSide.BUY and inst_map[iid].asset_class.value == v.asset_class:
                        new_q = _quantize_qty(item.quantity * Decimal("0.50"))
                        if new_q > ZERO and new_q * item.reference_price >= policy.minimum_trade_notional:
                            order_map[iid] = item.model_copy(update={"quantity": new_q})
                        else:
                            order_map.pop(iid, None)
            elif rid == "ASSET_CLASS_BAND_MIN":
                for iid, item in list(order_map.items()):
                    if item.side == OrderSide.SELL and item.reason != "remediation" and inst_map[iid].asset_class.value == v.asset_class:
                        order_map.pop(iid, None)
            elif rid in {"INSUFFICIENT_CASH", "MIN_CASH_WEIGHT", "MIN_LIQUID_WEIGHT"}:
                for iid, item in list(order_map.items()):
                    if item.side == OrderSide.BUY:
                        factor = Decimal("0.50") if inst_map[iid].liquidity_tier != LiquidityTier.HIGH or rid != "MIN_LIQUID_WEIGHT" else Decimal("0.75")
                        new_q = _quantize_qty(item.quantity * factor)
                        if new_q > ZERO and new_q * item.reference_price >= policy.minimum_trade_notional:
                            order_map[iid] = item.model_copy(update={"quantity": new_q})
                        else:
                            order_map.pop(iid, None)
            elif rid == "TURNOVER_LIMIT":
                if v.actual is not None and v.limit is not None and v.actual > ZERO:
                    scale = min(Decimal("0.90"), (v.limit / v.actual) * Decimal("0.92"))
                else:
                    scale = Decimal("0.70")
                for iid, item in list(order_map.items()):
                    new_q = _quantize_qty(item.quantity * scale)
                    if new_q > ZERO and new_q * item.reference_price >= policy.minimum_trade_notional:
                        order_map[iid] = item.model_copy(update={"quantity": new_q})
                    else:
                        order_map.pop(iid, None)
            elif rid == "NO_BREACH_REDUCTION" or v.classification in {"WORSENED", "EXECUTION_COST"}:
                # Drop non-remediation buys so remediation sells dominate and fee drift is avoided.
                for iid, item in list(order_map.items()):
                    if item.side == OrderSide.BUY:
                        order_map.pop(iid, None)

        final_items = self._finalize_items(
            list(order_map.values()),
            client,
            policy,
            portfolio,
            inst_map,
            nav,
            snapshot.decision_day,
            apply_turnover_cap=True,
        )
        # Ensure retry never submits the exact same rejected order set.
        if final_items == previous_intent.orders and final_items:
            trimmed = [
                it.model_copy(update={"quantity": _quantize_qty(it.quantity * Decimal("0.80"))})
                for it in final_items
            ]
            final_items = self._finalize_items(
                trimmed, client, policy, portfolio, inst_map, nav, snapshot.decision_day, apply_turnover_cap=True
            )

        status = TradeIntentStatus.PROPOSED if final_items else TradeIntentStatus.NO_OP
        return TradeIntent(
            client_id=client.client_id,
            decision_day=snapshot.decision_day,
            execution_day=snapshot.execution_day,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            status=status,
            is_remediation_only=previous_intent.is_remediation_only,
            orders=final_items,
            target_weights=previous_intent.target_weights,
            target_cash_weight=previous_intent.target_cash_weight,
            rationale=(
                f"Retry 1 trimmed orders based on {len(violations)} compliance violation(s)"
                if final_items
                else "Retry 1 trimming left no viable orders; converting to NO_OP"
            ),
        )

    def build_remediation_only_intent(
        self,
        previous_intent: TradeIntent,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instruments: Sequence[Instrument],
        market_research: MarketResearchOutput,
        risk_assessment: RiskAssessmentOutput,
    ) -> TradeIntent:
        """Retry 2: Remediation-only intent excluding all optional alpha/drift trades."""
        inst_map = {inst.instrument_id: inst for inst in instruments}
        snapshot = market_research.snapshot
        prices = snapshot.closing_prices
        nav = risk_assessment.portfolio_nav
        held_qty = portfolio.quantity_map()

        raw_sells: dict[str, TradeIntentItem] = {}

        def _add_sell(iid: str, desired_qty: Decimal) -> None:
            inst = inst_map.get(iid)
            if inst is None or not inst.is_tradeable:
                return
            avail = held_qty.get(iid, ZERO)
            qty = min(_quantize_qty(desired_qty), avail)
            if qty <= ZERO or qty * prices[iid] < policy.minimum_trade_notional:
                return
            existing = raw_sells.get(iid)
            if existing is None or qty > existing.quantity:
                raw_sells[iid] = TradeIntentItem(
                    instrument_id=iid,
                    side=OrderSide.SELL,
                    quantity=qty,
                    reference_price=prices[iid],
                    reason="remediation",
                )

        for v in risk_assessment.passive_breaches:
            if v.rule_id in {
                "RESTRICTED_INSTRUMENT_HOLDING",
                "RESTRICTED_ASSET_CLASS_HOLDING",
                "UNSUITABLE_RISK_TIER_HOLDING",
            } and v.instrument_id:
                _add_sell(v.instrument_id, held_qty.get(v.instrument_id, ZERO))
            elif v.rule_id == "SINGLE_INSTRUMENT_CONCENTRATION" and v.instrument_id:
                excess_dollars = max(ZERO, v.excess_amount * nav)
                qty = (excess_dollars / prices[v.instrument_id]) * Decimal("1.02") + QTY_QUANTUM
                _add_sell(v.instrument_id, qty)
            elif v.rule_id == "ASSET_CLASS_BAND_MAX" and v.asset_class:
                excess_dollars = max(ZERO, v.excess_amount * nav)
                class_holdings = [
                    h for h in portfolio.holdings
                    if inst_map[h.instrument_id].asset_class.value == v.asset_class
                    and inst_map[h.instrument_id].is_tradeable
                ]
                total_class_val = sum((h.quantity * prices[h.instrument_id] for h in class_holdings), ZERO)
                if total_class_val > ZERO:
                    for h in class_holdings:
                        share = (h.quantity * prices[h.instrument_id]) / total_class_val
                        qty = ((excess_dollars * share) / prices[h.instrument_id]) * Decimal("1.02") + QTY_QUANTUM
                        _add_sell(h.instrument_id, qty)
            elif v.rule_id in {"MIN_CASH_WEIGHT", "MIN_LIQUID_WEIGHT"}:
                needed_dollars = max(ZERO, v.excess_amount * nav) * Decimal("1.05")
                # Prefer selling non-high-liquidity holdings first, then largest tradeable holdings.
                candidates = sorted(
                    (h for h in portfolio.holdings if inst_map[h.instrument_id].is_tradeable),
                    key=lambda h: (
                        inst_map[h.instrument_id].liquidity_tier == LiquidityTier.HIGH,
                        -(h.quantity * prices[h.instrument_id]),
                    ),
                )
                remaining = needed_dollars
                for h in candidates:
                    if remaining <= ZERO:
                        break
                    val = h.quantity * prices[h.instrument_id]
                    sell_val = min(val, remaining)
                    _add_sell(h.instrument_id, sell_val / prices[h.instrument_id] + QTY_QUANTUM)
                    remaining -= sell_val

        final_items = self._finalize_items(
            list(raw_sells.values()),
            client,
            policy,
            portfolio,
            inst_map,
            nav,
            snapshot.decision_day,
            apply_turnover_cap=True,
        )
        if final_items == previous_intent.orders and final_items:
            trimmed = [
                it.model_copy(update={"quantity": _quantize_qty(it.quantity * Decimal("0.75"))})
                for it in final_items
            ]
            final_items = self._finalize_items(
                trimmed, client, policy, portfolio, inst_map, nav, snapshot.decision_day, apply_turnover_cap=True
            )

        status = TradeIntentStatus.PROPOSED if final_items else TradeIntentStatus.NO_OP
        return TradeIntent(
            client_id=client.client_id,
            decision_day=snapshot.decision_day,
            execution_day=snapshot.execution_day,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            status=status,
            is_remediation_only=True,
            orders=final_items,
            target_weights=previous_intent.target_weights,
            target_cash_weight=previous_intent.target_cash_weight,
            rationale=(
                f"Retry 2 remediation-only intent with {len(final_items)} sell order(s)"
                if final_items
                else "Retry 2 found no valid remediation trades; returning NO_OP"
            ),
        )
