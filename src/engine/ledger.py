from __future__ import annotations

from decimal import Decimal
from threading import RLock
import hashlib

from src.engine.costs import ExecutionCostModel
from src.engine.rules import (
    compare_pre_post_violations,
    evaluate_portfolio_rules,
    unresolved_passive_violations,
)
from src.engine.validator import (
    _is_nonnegative_finite_decimal,
    _is_positive_finite_decimal,
    receipt_digest,
    validate_estimated_costs,
)
from src.models.accounting import JournalEntry
from src.models.client import ClientProfile
from src.models.instrument import Instrument
from src.models.orders import OrderBatch, OrderSide
from src.models.policy import PolicyConstraints
from src.models.portfolio import Holding, PortfolioState, PriceBook
from src.models.receipts import ValidationReceipt, Violation
from src.models.transactions import Transaction


class LedgerError(RuntimeError):
    pass


class Ledger:
    """In-memory, append-only portfolio ledger for deterministic Stage 1 execution."""

    def __init__(self, validator, cost_model: ExecutionCostModel | None = None):
        if validator is None:
            raise ValueError("Ledger requires the Validator instance that issues commit receipts")
        self._validator = validator
        self._cost_model = cost_model or validator.cost_model
        self._portfolios: dict[str, PortfolioState] = {}
        self._transactions: list[Transaction] = []
        self._journal_entries: list[JournalEntry] = []
        self._lock = RLock()

    def open_account(
        self,
        client: ClientProfile,
        initial_cash: Decimal | None = None,
        initial_holdings: tuple[Holding, ...] = (),
    ) -> PortfolioState:
        with self._lock:
            if client.client_id in self._portfolios:
                raise LedgerError(f"Account already exists: {client.client_id}")
            portfolio = PortfolioState(
                client_id=client.client_id, version=0,
                cash=initial_cash if initial_cash is not None else client.initial_capital,
                holdings=initial_holdings,
            )
            self._portfolios[client.client_id] = portfolio
            return portfolio

    def get_portfolio(self, client_id: str) -> PortfolioState:
        with self._lock:
            try:
                return self._portfolios[client_id]
            except KeyError as exc:
                raise LedgerError(f"Unknown client account: {client_id}") from exc

    @property
    def transactions(self) -> tuple[Transaction, ...]:
        with self._lock:
            return tuple(self._transactions)

    @property
    def journal_entries(self) -> tuple[JournalEntry, ...]:
        with self._lock:
            return tuple(self._journal_entries)

    def commit(
        self,
        batch: OrderBatch,
        receipt: ValidationReceipt,
        client: ClientProfile,
        policy: PolicyConstraints,
        instruments: tuple[Instrument, ...] | list[Instrument],
        price_book: PriceBook,
    ) -> PortfolioState:
        """Verify receipt against current state, then atomically commit the complete batch."""
        with self._lock:
            current = self.get_portfolio(batch.client_id)
            if not receipt.approved:
                raise LedgerError("Cannot commit a rejected validation receipt")
            if not self._validator.issued_by_this_validator(receipt):
                raise LedgerError("Receipt was not issued by this Validator instance or has been altered")
            if receipt.batch_id != batch.batch_id or receipt.client_id != batch.client_id:
                raise LedgerError("Validation receipt does not match this order batch")
            if receipt.portfolio_version != current.version or batch.base_portfolio_version != current.version:
                raise LedgerError("Validation receipt or batch references a stale portfolio version")
            if receipt.policy_version != policy.policy_version or batch.policy_version != policy.policy_version:
                raise LedgerError("Validation receipt or batch references a stale policy version")
            if policy.client_id != client.client_id or client.client_id != current.client_id:
                raise LedgerError("Client, policy and ledger account do not match")
            if policy.max_instrument_risk_tier > client.max_suitable_risk_tier:
                raise LedgerError("Policy risk-tier ceiling exceeds the client's suitability profile")
            if batch.price_book_day != price_book.as_of_day:
                raise LedgerError("Order batch price-book day is stale")

            instrument_map = {instrument.instrument_id: instrument for instrument in instruments}
            if len(instrument_map) != len(instruments):
                raise LedgerError("Instrument catalog contains duplicate instrument IDs")
            price_map = price_book.price_map()
            if not _is_nonnegative_finite_decimal(current.cash):
                raise LedgerError("Portfolio cash must be finite and non-negative")
            for holding in current.holdings:
                if not _is_nonnegative_finite_decimal(holding.quantity):
                    raise LedgerError(f"Holding quantity must be finite and non-negative: {holding.instrument_id}")
                if holding.instrument_id not in instrument_map or holding.instrument_id not in price_map:
                    raise LedgerError(f"Existing holding has no instrument definition or current price: {holding.instrument_id}")
                if not _is_positive_finite_decimal(price_map[holding.instrument_id]):
                    raise LedgerError(f"Existing holding market price must be finite and positive: {holding.instrument_id}")
            nav = current.market_value(price_map)
            if not _is_positive_finite_decimal(nav):
                raise LedgerError("Portfolio NAV must be positive")
            if not batch.orders:
                raise LedgerError("OrderBatch must contain at least one order")
            seen_order_instruments: set[str] = set()
            for order in batch.orders:
                if not isinstance(order.instrument_id, str) or not order.instrument_id.strip():
                    raise LedgerError("Order instrument_id must be a non-empty string")
                if order.instrument_id in seen_order_instruments:
                    raise LedgerError(f"Batch contains duplicate orders for instrument: {order.instrument_id}")
                seen_order_instruments.add(order.instrument_id)
                if not isinstance(order.side, OrderSide):
                    raise LedgerError(f"Order side is invalid for instrument: {order.instrument_id}")
                if not _is_positive_finite_decimal(order.quantity):
                    raise LedgerError(f"Order quantity must be finite and positive for instrument: {order.instrument_id}")
                if not _is_positive_finite_decimal(order.reference_price):
                    raise LedgerError(f"Order reference price must be finite and positive for instrument: {order.instrument_id}")
                if order.instrument_id not in instrument_map or order.instrument_id not in price_map:
                    raise LedgerError("Batch contains an unknown or unpriced instrument")
                if not _is_positive_finite_decimal(price_map[order.instrument_id]):
                    raise LedgerError(f"Market price must be finite and positive for instrument: {order.instrument_id}")
            expected_costs = self._cost_model.estimate(batch, instrument_map, nav)
            cost_mismatch = validate_estimated_costs(batch, expected_costs)
            if cost_mismatch is not None:
                raise LedgerError(cost_mismatch)
            if expected_costs.total_cost >= nav:
                raise LedgerError("Estimated transaction costs are greater than or equal to portfolio NAV")
            expected_digest = receipt_digest(client.client_id, current.version, policy.policy_version, batch, expected_costs)
            if receipt.digest != expected_digest or receipt.estimated_costs != expected_costs:
                raise LedgerError("Validation receipt digest or estimated costs do not match the current batch/state")

            turnover = sum((order.quantity * order.reference_price for order in batch.orders), Decimal("0")) / (Decimal("2") * nav)
            if turnover > policy.max_turnover_weight:
                raise LedgerError("Order batch exceeds maximum one-way turnover")

            # Recompute proposed state; do not trust the projected values carried in the receipt.
            quantities = current.quantity_map()
            cash = current.cash
            cost_by_order = list(expected_costs.items)
            indexed = list(enumerate(batch.orders))
            ordered = sorted(indexed, key=lambda pair: (pair[1].side != OrderSide.SELL, pair[0]))
            for original_index, order in ordered:
                if order.instrument_id not in instrument_map or order.instrument_id not in price_map:
                    raise LedgerError("Batch contains an unknown or unpriced instrument")
                if order.reference_price != price_map[order.instrument_id]:
                    raise LedgerError("Batch reference price no longer matches PriceBook")
                instrument = instrument_map[order.instrument_id]
                if not instrument.is_tradeable:
                    raise LedgerError("Instrument is halted or suspended")
                if order.side == OrderSide.BUY:
                    if order.instrument_id in client.restricted_instrument_ids or order.instrument_id in policy.restricted_instrument_ids:
                        raise LedgerError("Instrument is restricted for this client")
                    if instrument.asset_class in client.restricted_asset_classes or instrument.asset_class in policy.restricted_asset_classes:
                        raise LedgerError("Asset class is restricted for this client")
                    if instrument.risk_tier > policy.max_instrument_risk_tier:
                        raise LedgerError("Instrument is unsuitable for this client's risk tier")
                if order.quantity * order.reference_price < policy.minimum_trade_notional:
                    raise LedgerError("Order is below the minimum trade notional")
                item = cost_by_order[original_index]
                notional = order.quantity * order.reference_price
                if order.side == OrderSide.SELL:
                    available = quantities.get(order.instrument_id, Decimal("0"))
                    if order.quantity > available:
                        raise LedgerError("Sell quantity exceeds current holdings")
                    quantities[order.instrument_id] = available - order.quantity
                    cash += notional - item.total_cost
                else:
                    quantities[order.instrument_id] = quantities.get(order.instrument_id, Decimal("0")) + order.quantity
                    cash -= notional + item.total_cost

            if cash < Decimal("0"):
                raise LedgerError("Commit would produce negative cash")
            sides_by_instrument: dict[str, set[OrderSide]] = {}
            for order in batch.orders:
                sides_by_instrument.setdefault(order.instrument_id, set()).add(order.side)
            if any(len(sides) > 1 for sides in sides_by_instrument.values()):
                raise LedgerError("Opposing buy/sell orders must be netted before commit")
            candidate = PortfolioState(
                client_id=current.client_id, version=current.version + 1, cash=cash,
                holdings=tuple(Holding(instrument_id=k, quantity=v) for k, v in sorted(quantities.items()) if v > Decimal("0")),
            )
            if receipt.projected_cash != candidate.cash or tuple(sorted(receipt.projected_holdings)) != tuple(sorted((k, v) for k, v in quantities.items() if v > Decimal("0"))):
                raise LedgerError("Receipt projected state does not match independently recomputed state")

            # Independent post-projection invariant check before any mutation.
            post_violations = evaluate_portfolio_rules(client, policy, candidate, instrument_map, price_map)
            post_at_pre_nav = evaluate_portfolio_rules(client, policy, candidate, instrument_map, price_map, cap_nav=nav)
            pre_violations = evaluate_portfolio_rules(client, policy, current, instrument_map, price_map)
            allowed, reasons = compare_pre_post_violations(
                pre_violations, post_violations, post_at_pre_nav=post_at_pre_nav
            )
            if not allowed:
                raise LedgerError("Post-trade invariants failed: " + "; ".join(v.rule_id for v in reasons))
            try:
                expected_unresolved = unresolved_passive_violations(pre_violations, post_violations)
            except ValueError as exc:
                raise LedgerError(str(exc)) from exc
            if receipt.unresolved_passive_breaches != expected_unresolved:
                raise LedgerError("Receipt unresolved-passive-breach report does not match the recomputed portfolio state")

            # Accounting conservation: internally traded notional cancels; NAV decreases only by costs.
            old_nav = current.market_value(price_map)
            new_nav = candidate.market_value(price_map)
            expected_nav = old_nav - expected_costs.total_cost
            if new_nav != expected_nav:
                raise LedgerError(f"NAV conservation failed: expected {expected_nav}, got {new_nav}")
            if receipt.projected_nav != expected_nav:
                raise LedgerError("Receipt projected NAV does not match independently recomputed NAV")
            if candidate.version != current.version + 1:
                raise LedgerError("Portfolio version increment invariant failed")

            # Build immutable transaction records first. Only mutate ledger after all checks pass.
            txs: list[Transaction] = []
            journal: list[JournalEntry] = []
            cash_cursor = current.cash
            for index, order in ordered:
                item = cost_by_order[index]
                notional = order.quantity * order.reference_price
                cash_cursor = cash_cursor + (notional - item.total_cost) if order.side == OrderSide.SELL else cash_cursor - (notional + item.total_cost)
                tx_id = hashlib.sha256(f"{receipt.receipt_id}:{index}".encode("utf-8")).hexdigest()[:32]
                txs.append(Transaction(
                    transaction_id=tx_id, batch_id=batch.batch_id,
                    validation_receipt_id=receipt.receipt_id, client_id=client.client_id,
                    portfolio_version=candidate.version, instrument_id=order.instrument_id,
                    side=order.side, quantity=order.quantity, reference_price=order.reference_price,
                    commission=item.commission, spread=item.spread, slippage=item.slippage,
                    cash_after=cash_cursor,
                ))
                notional = order.quantity * order.reference_price
                if order.side == OrderSide.BUY:
                    journal.extend((
                        JournalEntry(entry_id=f"{tx_id}:asset", transaction_id=tx_id, client_id=client.client_id,
                                     account=f"ASSET:{order.instrument_id}", debit=notional, credit=Decimal("0")),
                        JournalEntry(entry_id=f"{tx_id}:cash-notional", transaction_id=tx_id, client_id=client.client_id,
                                     account="CASH", debit=Decimal("0"), credit=notional),
                    ))
                else:
                    journal.extend((
                        JournalEntry(entry_id=f"{tx_id}:cash-notional", transaction_id=tx_id, client_id=client.client_id,
                                     account="CASH", debit=notional, credit=Decimal("0")),
                        JournalEntry(entry_id=f"{tx_id}:asset", transaction_id=tx_id, client_id=client.client_id,
                                     account=f"ASSET:{order.instrument_id}", debit=Decimal("0"), credit=notional),
                    ))
                if item.total_cost > Decimal("0"):
                    journal.extend((
                        JournalEntry(entry_id=f"{tx_id}:cost-expense", transaction_id=tx_id, client_id=client.client_id,
                                     account="TRANSACTION_COST_EXPENSE", debit=item.total_cost, credit=Decimal("0")),
                        JournalEntry(entry_id=f"{tx_id}:cost-cash", transaction_id=tx_id, client_id=client.client_id,
                                     account="CASH", debit=Decimal("0"), credit=item.total_cost),
                    ))

            total_debits = sum((entry.debit for entry in journal), Decimal("0"))
            total_credits = sum((entry.credit for entry in journal), Decimal("0"))
            if total_debits != total_credits:
                raise LedgerError(f"Double-entry journal is unbalanced: debits={total_debits}, credits={total_credits}")

            self._portfolios[client.client_id] = candidate
            self._transactions.extend(txs)
            self._journal_entries.extend(journal)
            self._validator.consume_receipt(receipt)
            return candidate
