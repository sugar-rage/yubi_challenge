from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from enum import StrEnum
import time
from typing import Protocol, Sequence

from src.engine.costs import ExecutionCostModel
from src.engine.ledger import Ledger
from src.engine.validator import Validator
from src.models.agents import TradeIntent, TradeIntentStatus
from src.models.client import ClientProfile
from src.models.instrument import Instrument
from src.models.market import MarketDaySnapshot
from src.models.orders import Order, OrderBatch, OrderSide
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState, PriceBook, PriceQuote
from src.models.receipts import ValidationReceipt

ZERO = Decimal("0")
QTY_QUANTUM = Decimal("0.01")


def _quantize_qty(value: Decimal) -> Decimal:
    return value.quantize(QTY_QUANTUM, rounding=ROUND_DOWN)


class ExecutionStatus(StrEnum):
    COMMITTED = "committed"
    REJECTED = "rejected"
    NO_ORDERS = "no_orders"


@dataclass(frozen=True)
class ExecutionOutcome:
    """Result of next-day order conversion, validation, and atomic ledger commit."""

    client_id: str
    execution_day: int
    status: ExecutionStatus
    batch: OrderBatch | None
    receipt: ValidationReceipt | None
    updated_portfolio: PortfolioState | None
    latency_ms: float
    rejection_reasons: tuple[str, ...] = ()


class LiquidityClearingInterface(Protocol):
    """Extension hook for Stage 4 cross-client pro-rata liquidity clearing.

    Stage 3 processes clients sequentially in deterministic client-ID order without
    simulating finite shared daily market volume.
    """

    def adjust_orders_for_liquidity(
        self,
        orders: tuple[Order, ...],
        execution_day: int,
    ) -> tuple[Order, ...]:
        ...


class SequentialClearingHouse:
    """Stage 3 pass-through clearing interface (no cross-client volume rationing)."""

    def adjust_orders_for_liquidity(
        self,
        orders: tuple[Order, ...],
        execution_day: int,
    ) -> tuple[Order, ...]:
        return orders


def build_execution_price_book(
    snapshot: MarketDaySnapshot,
    *,
    use_vwap: bool = False,
) -> PriceBook:
    """Build day-d execution PriceBook from actual day-d open prices.

    Never fabricates VWAP from OHLC averages; VWAP would only be used if a
    supplied market-data source explicitly provided true VWAP observations.
    """
    if use_vwap:
        raise NotImplementedError(
            "MarketDaySnapshot does not contain true VWAP observations; "
            "Stage 3 strictly uses actual next-day open prices without fabricating VWAP"
        )
    return PriceBook(
        as_of_day=snapshot.trading_day,
        quotes=tuple(
            PriceQuote(
                instrument_id=bar.instrument_id,
                price=bar.open,
                as_of_day=snapshot.trading_day,
            )
            for bar in snapshot.bars
        ),
    )


class ExecutionEngine:
    """Converts day-(d-1) TradeIntents into day-d OrderBatches and commits via Stage 1 Validator+Ledger."""

    def __init__(
        self,
        validator: Validator,
        ledger: Ledger,
        clearing: LiquidityClearingInterface | None = None,
    ) -> None:
        self.validator = validator
        self.ledger = ledger
        self.cost_model: ExecutionCostModel = validator.cost_model
        self.clearing = clearing or SequentialClearingHouse()

    def _build_executable_orders(
        self,
        intent: TradeIntent,
        client: ClientProfile,
        policy: PolicyConstraints,
        portfolio: PortfolioState,
        instrument_map: dict[str, Instrument],
        exec_price_book: PriceBook,
    ) -> tuple[Order, ...]:
        if intent.status != TradeIntentStatus.PROPOSED or not intent.orders:
            return ()

        price_map = exec_price_book.price_map()
        exec_day = exec_price_book.as_of_day
        held_qty = portfolio.quantity_map()
        nav = portfolio.market_value(price_map)
        if nav <= ZERO:
            return ()

        restricted_ids = client.restricted_instrument_ids | policy.restricted_instrument_ids
        restricted_classes = client.restricted_asset_classes | policy.restricted_asset_classes
        max_tier = min(client.max_suitable_risk_tier, policy.max_instrument_risk_tier)

        sells: list[Order] = []
        buys: list[Order] = []

        # Process sells first, preserving one net order per instrument using day-d execution prices.
        seen_ids: set[str] = set()
        for item in intent.orders:
            iid = item.instrument_id
            if iid in seen_ids or iid not in instrument_map or iid not in price_map:
                continue
            inst = instrument_map[iid]
            if not inst.is_tradeable:
                continue
            seen_ids.add(iid)
            exec_price = price_map[iid]
            qty = _quantize_qty(item.quantity)

            if item.side == OrderSide.SELL:
                qty = min(qty, _quantize_qty(held_qty.get(iid, ZERO)))
                if qty > ZERO and qty * exec_price >= policy.minimum_trade_notional:
                    sells.append(
                        Order(
                            instrument_id=iid,
                            side=OrderSide.SELL,
                            quantity=qty,
                            reference_price=exec_price,
                        )
                    )
            else:
                if iid in restricted_ids or inst.asset_class in restricted_classes or inst.risk_tier > max_tier:
                    continue
                if qty > ZERO and qty * exec_price >= policy.minimum_trade_notional:
                    buys.append(
                        Order(
                            instrument_id=iid,
                            side=OrderSide.BUY,
                            quantity=qty,
                            reference_price=exec_price,
                        )
                    )

        combined = sells + buys
        if not combined:
            return ()

        # Conservatively trim orders if day-d open gap pushes gross turnover over limit.
        max_gross = Decimal("2") * nav * policy.max_turnover_weight * Decimal("0.98")
        gross = sum((o.quantity * o.reference_price for o in combined), ZERO)
        if gross > max_gross and max_gross > ZERO:
            scale = max_gross / gross
            rescaled_sells: list[Order] = []
            rescaled_buys: list[Order] = []
            for o in sells:
                q = _quantize_qty(o.quantity * scale)
                if q > ZERO and q * o.reference_price >= policy.minimum_trade_notional:
                    rescaled_sells.append(o.model_copy(update={"quantity": q}))
            for o in buys:
                q = _quantize_qty(o.quantity * scale)
                if q > ZERO and q * o.reference_price >= policy.minimum_trade_notional:
                    rescaled_buys.append(o.model_copy(update={"quantity": q}))
            sells, buys = rescaled_sells, rescaled_buys
            combined = sells + buys
            if not combined:
                return ()

        # Project cash affordability at day-d execution prices (sells before buys) with Stage 1 costs.
        if buys:
            probe_batch = OrderBatch(
                batch_id=f"PROBE-{client.client_id}-{exec_day}",
                client_id=client.client_id,
                base_portfolio_version=portfolio.version,
                policy_version=policy.policy_version,
                price_book_day=exec_day,
                orders=tuple(combined),
            )
            est_costs = self.cost_model.estimate(probe_batch, instrument_map, nav)
            sell_proceeds = sum((o.quantity * o.reference_price for o in sells), ZERO)
            buy_notional = sum((o.quantity * o.reference_price for o in buys), ZERO)
            min_cash_dollars = (nav - est_costs.total_cost) * policy.min_cash_weight
            available_for_buys = portfolio.cash + sell_proceeds - est_costs.total_cost - min_cash_dollars
            if buy_notional > available_for_buys:
                if available_for_buys <= ZERO:
                    buys = []
                else:
                    scale = (available_for_buys / buy_notional) * Decimal("0.98")
                    trimmed_buys: list[Order] = []
                    for o in buys:
                        q = _quantize_qty(o.quantity * scale)
                        if q > ZERO and q * o.reference_price >= policy.minimum_trade_notional:
                            trimmed_buys.append(o.model_copy(update={"quantity": q}))
                    buys = trimmed_buys

        final_orders = tuple(sells + buys)
        return self.clearing.adjust_orders_for_liquidity(final_orders, exec_day)

    def execute_intent(
        self,
        intent: TradeIntent,
        client: ClientProfile,
        policy: PolicyConstraints,
        instruments: Sequence[Instrument],
        execution_price_book: PriceBook,
    ) -> ExecutionOutcome:
        """Convert TradeIntent at day-d open prices, validate fresh receipt, and commit atomically."""
        t0 = time.perf_counter()
        exec_day = execution_price_book.as_of_day
        if intent.execution_day != exec_day:
            raise ValueError(
                f"Execution day mismatch: intent expects day {intent.execution_day}, "
                f"PriceBook is day {exec_day}"
            )

        portfolio = self.ledger.get_portfolio(client.client_id)
        inst_tuple = tuple(instruments)
        inst_map = {inst.instrument_id: inst for inst in inst_tuple}

        orders = self._build_executable_orders(
            intent, client, policy, portfolio, inst_map, execution_price_book
        )
        if not orders:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionOutcome(
                client_id=client.client_id,
                execution_day=exec_day,
                status=ExecutionStatus.NO_ORDERS,
                batch=None,
                receipt=None,
                updated_portfolio=portfolio,
                latency_ms=latency_ms,
            )

        batch_id = f"EXEC-D{exec_day:03d}-{client.client_id}-V{portfolio.version}"
        batch = OrderBatch(
            batch_id=batch_id,
            client_id=client.client_id,
            base_portfolio_version=portfolio.version,
            policy_version=policy.policy_version,
            price_book_day=exec_day,
            orders=orders,
        )
        receipt = self.validator.validate(
            batch, client, policy, portfolio, inst_tuple, execution_price_book
        )
        if not receipt.approved:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ExecutionOutcome(
                client_id=client.client_id,
                execution_day=exec_day,
                status=ExecutionStatus.REJECTED,
                batch=batch,
                receipt=receipt,
                updated_portfolio=portfolio,
                latency_ms=latency_ms,
                rejection_reasons=tuple(f"{v.rule_id}:{v.classification}" for v in receipt.violations),
            )

        updated = self.ledger.commit(
            batch, receipt, client, policy, inst_tuple, execution_price_book
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionOutcome(
            client_id=client.client_id,
            execution_day=exec_day,
            status=ExecutionStatus.COMMITTED,
            batch=batch,
            receipt=receipt,
            updated_portfolio=updated,
            latency_ms=latency_ms,
        )

