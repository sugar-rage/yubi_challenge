from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import time
from typing import Sequence

import numpy as np

from src.agents.market_agent import MarketResearchAgent, MarketResearchOutput
from src.config import build_default_policy
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.data.market_feed import HistoricalMarketFeed
from src.engine.covariance import TRADING_DAYS_PER_YEAR
from src.engine.execution import ExecutionEngine, ExecutionStatus, build_execution_price_book
from src.engine.ledger import Ledger
from src.engine.risk_envelope import STRATEGIC_DEFAULTS
from src.engine.rules import evaluate_portfolio_rules
from src.engine.validator import Validator
from src.models.agents import MonitoringResult, TradeIntentStatus, TriggerReason
from src.models.client import ClientProfile, RiskProfile
from src.models.instrument import AssetClass, Instrument
from src.models.orders import OrderSide
from src.models.policy import PolicyConstraints
from src.models.portfolio import PortfolioState
from src.models.receipts import ValidationReceipt
from src.workflow.graph import ClientDecisionGraph

ZERO = Decimal("0")


def generate_client_cohort(
    num_clients: int = 50,
    seed: int = 42,
    effective_date: date = date(2025, 1, 2),
) -> tuple[tuple[ClientProfile, PolicyConstraints], ...]:
    """Deterministically generate distinct client profiles and feasible Stage 1 policies."""
    if num_clients < 1:
        raise ValueError("num_clients must be >= 1")

    rng = np.random.default_rng(seed + 1000)
    profiles_pool = (
        [RiskProfile.CONSERVATIVE] * max(1, round(num_clients * 0.30))
        + [RiskProfile.MODERATE] * max(1, round(num_clients * 0.40))
        + [RiskProfile.AGGRESSIVE] * max(1, num_clients)
    )[:num_clients]
    rng.shuffle(profiles_pool)

    goals = {
        RiskProfile.CONSERVATIVE: ("Capital preservation", "Income stability", "Near-term liquidity reserve"),
        RiskProfile.MODERATE: ("Balanced wealth growth", "Retirement accumulation", "Inflation-adjusted income"),
        RiskProfile.AGGRESSIVE: ("Long-term capital appreciation", "High-growth compounding", "Endowment expansion"),
    }

    cohort: list[tuple[ClientProfile, PolicyConstraints]] = []
    for idx in range(num_clients):
        cid = f"C{idx + 1:03d}"
        rp = profiles_pool[idx]
        cap_k = int(rng.integers(75, 1500))
        capital = Decimal(cap_k * 1000)
        horizon = int(rng.integers(2, 10)) if rp == RiskProfile.CONSERVATIVE else (
            int(rng.integers(5, 20)) if rp == RiskProfile.MODERATE else int(rng.integers(10, 36))
        )
        goal_list = goals[rp]
        goal = goal_list[idx % len(goal_list)]

        restricted_ids: frozenset[str] = frozenset()
        restricted_classes: frozenset[AssetClass] = frozenset()
        if idx % 7 == 0:
            restricted_classes = frozenset({AssetClass.COMMODITY})
        elif idx % 9 == 0:
            restricted_ids = frozenset({"EQ_LC_TECH"})

        client = ClientProfile(
            client_id=cid,
            risk_profile=rp,
            investment_horizon_years=horizon,
            initial_capital=capital,
            investment_goal=goal,
            restricted_instrument_ids=restricted_ids,
            restricted_asset_classes=restricted_classes,
        )
        policy = build_default_policy(client, policy_version=f"v1-{cid}", effective_date=effective_date)
        cohort.append((client, policy))

    cohort.sort(key=lambda pair: pair[0].client_id)
    return tuple(cohort)


@dataclass
class _ClientTracker:
    client: ClientProfile
    policy: PolicyConstraints
    peak_nav: Decimal
    max_drawdown: float = 0.0
    previous_target_weights: dict[str, float] | None = None
    previous_target_cash: float | None = None
    drawdown_alert_level: int = 0  # 0=none, 1=warning, 2=severe
    halted_notified_day: int = -1
    daily_navs: list[float] = field(default_factory=list)
    daily_returns: list[float] = field(default_factory=list)
    total_traded_notional: Decimal = ZERO
    total_costs: Decimal = ZERO
    trades_executed: int = 0


@dataclass(frozen=True)
class ComplianceEventRecord:
    trading_day: int
    client_id: str
    event_type: str
    rule_ids: tuple[str, ...]
    details: str


@dataclass(frozen=True)
class InvariantScanReport:
    passed: bool
    receipt_coverage: float
    newly_executed_violations: int
    executed_unsuitable_trades: int
    journal_debits: Decimal
    journal_credits: Decimal
    discrepancies: tuple[str, ...]


@dataclass(frozen=True)
class ClientPerformanceSummary:
    client_id: str
    risk_profile: str
    initial_nav: float
    final_nav: float
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    turnover: float
    total_transaction_costs: float
    trades_executed: int
    final_unresolved_passive_breaches: int


@dataclass(frozen=True)
class SimulationResult:
    seed: int
    num_clients: int
    warmup_days: int
    live_days: int
    total_monitoring_evaluations: int
    langgraph_invocations: int
    retry_count: int
    remediation_only_executions: int
    noop_escalations: int
    rejected_order_batches: int
    validator_rejections: int
    solver_fallback_count: int
    newly_executed_violations: int
    executed_unsuitable_trades: int
    unresolved_passive_breaches_final: int
    passive_breach_client_days: int
    receipt_coverage: float
    benchmark_total_return: float
    benchmark_annualized_return: float
    aggregate_initial_nav: float
    aggregate_final_nav: float
    aggregate_total_return: float
    aggregate_annualized_return: float
    aggregate_sharpe_ratio: float
    aggregate_max_drawdown: float
    aggregate_turnover: float
    aggregate_transaction_costs: float
    risk_profile_summary: dict[str, dict[str, float]]
    graph_latency_ms_p50: float
    graph_latency_ms_p95: float
    graph_latency_ms_p99: float
    execution_latency_ms_p50: float
    execution_latency_ms_p95: float
    execution_latency_ms_p99: float
    total_runtime_seconds: float
    invariant_scan: InvariantScanReport
    client_summaries: tuple[ClientPerformanceSummary, ...]
    daily_nav_history: tuple[dict[str, object], ...]
    compliance_events: tuple[ComplianceEventRecord, ...]
    ledger: Ledger
    committed_receipts: tuple[ValidationReceipt, ...]


def _latency_percentiles(samples: list[float]) -> tuple[float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0
    arr = np.asarray(samples, dtype=np.float64)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
    )


def scan_ledger_invariants(
    ledger: Ledger,
    cohort: Sequence[tuple[ClientProfile, PolicyConstraints]],
    instruments: Sequence[Instrument],
    committed_receipts: Sequence[ValidationReceipt],
) -> InvariantScanReport:
    """Independently reconstruct cash/holdings from transactions and verify every invariant."""
    inst_map = {inst.instrument_id: inst for inst in instruments}
    receipt_map = {r.receipt_id: r for r in committed_receipts}
    policy_map = {c.client_id: p for c, p in cohort}
    client_map = {c.client_id: c for c, _ in cohort}

    discrepancies: list[str] = []
    unsuitable_trades = 0
    new_exec_violations = 0
    tx_with_receipt = 0

    reconstructed_cash = {c.client_id: c.initial_capital for c, _ in cohort}
    reconstructed_qty: dict[str, dict[str, Decimal]] = {c.client_id: {} for c, _ in cohort}
    last_version = {c.client_id: 0 for c, _ in cohort}

    for tx in ledger.transactions:
        cid = tx.client_id
        receipt = receipt_map.get(tx.validation_receipt_id)
        if receipt is None or not receipt.approved:
            discrepancies.append(f"Transaction {tx.transaction_id} lacks an approved ValidationReceipt")
        else:
            tx_with_receipt += 1
            if receipt.violations:
                new_exec_violations += len(receipt.violations)
                discrepancies.append(f"Receipt {receipt.receipt_id} approved despite violations")

        client = client_map[cid]
        policy = policy_map[cid]
        inst = inst_map[tx.instrument_id]
        if not inst.is_tradeable:
            unsuitable_trades += 1
            discrepancies.append(f"Executed trade on non-tradeable instrument {tx.instrument_id}")

        if tx.side == OrderSide.BUY:
            if (
                tx.instrument_id in (client.restricted_instrument_ids | policy.restricted_instrument_ids)
                or inst.asset_class in (client.restricted_asset_classes | policy.restricted_asset_classes)
                or inst.risk_tier > min(client.max_suitable_risk_tier, policy.max_instrument_risk_tier)
            ):
                unsuitable_trades += 1
                discrepancies.append(f"Executed unsuitable BUY {tx.instrument_id} for {cid}")

        notional = tx.quantity * tx.reference_price
        fees = tx.commission + tx.spread + tx.slippage
        if tx.side == OrderSide.SELL:
            reconstructed_cash[cid] += notional - fees
            prev_q = reconstructed_qty[cid].get(tx.instrument_id, ZERO)
            reconstructed_qty[cid][tx.instrument_id] = prev_q - tx.quantity
            if reconstructed_qty[cid][tx.instrument_id] < ZERO:
                discrepancies.append(f"Negative reconstructed position for {cid}:{tx.instrument_id}")
        else:
            reconstructed_cash[cid] -= notional + fees
            reconstructed_qty[cid][tx.instrument_id] = reconstructed_qty[cid].get(tx.instrument_id, ZERO) + tx.quantity
            if reconstructed_cash[cid] < ZERO:
                discrepancies.append(f"Negative reconstructed cash for {cid}")

        last_version[cid] = max(last_version[cid], tx.portfolio_version)

    for client, _ in cohort:
        cid = client.client_id
        actual = ledger.get_portfolio(cid)
        if actual.cash != reconstructed_cash[cid]:
            discrepancies.append(f"Cash mismatch for {cid}: ledger={actual.cash}, recon={reconstructed_cash[cid]}")
        expected_holdings = {k: v for k, v in reconstructed_qty[cid].items() if v > ZERO}
        if actual.quantity_map() != expected_holdings:
            discrepancies.append(f"Holdings mismatch for {cid}")

    total_debits = sum((e.debit for e in ledger.journal_entries), ZERO)
    total_credits = sum((e.credit for e in ledger.journal_entries), ZERO)
    if total_debits != total_credits:
        discrepancies.append(f"Unbalanced journal: debits={total_debits}, credits={total_credits}")

    total_txs = len(ledger.transactions)
    coverage = (tx_with_receipt / total_txs) if total_txs > 0 else 1.0
    return InvariantScanReport(
        passed=(len(discrepancies) == 0 and new_exec_violations == 0 and unsuitable_trades == 0),
        receipt_coverage=coverage,
        newly_executed_violations=new_exec_violations,
        executed_unsuitable_trades=unsuitable_trades,
        journal_debits=total_debits,
        journal_credits=total_credits,
        discrepancies=tuple(discrepancies),
    )


class PortfolioSimulator:
    """End-to-end 50-client × 500-day deterministic Stage 3 simulation engine."""

    def __init__(
        self,
        *,
        seed: int = 42,
        num_clients: int = 50,
        warmup_days: int = 60,
        live_days: int = 500,
        drift_threshold: float = 0.025,
        weekly_rebalance_days: int = 5,
    ) -> None:
        self.seed = int(seed)
        self.num_clients = int(num_clients)
        self.warmup_days = int(warmup_days)
        self.live_days = int(live_days)
        self.drift_threshold = float(drift_threshold)
        self.weekly_rebalance_days = int(weekly_rebalance_days)

    def _monitor_client(
        self,
        tracker: _ClientTracker,
        portfolio: PortfolioState,
        instruments: Sequence[Instrument],
        inst_map: dict[str, Instrument],
        market_research: MarketResearchOutput,
        execution_day: int,
        live_start_day: int,
    ) -> MonitoringResult:
        snap = market_research.snapshot
        price_map = snap.closing_prices
        nav = portfolio.market_value(price_map)
        current_weights = {
            h.instrument_id: float((h.quantity * price_map[h.instrument_id]) / nav)
            for h in portfolio.holdings
        }
        current_cash_weight = float(portfolio.cash / nav)

        max_drift = 0.0
        if tracker.previous_target_weights is not None:
            all_ids = set(current_weights.keys()) | set(tracker.previous_target_weights.keys())
            for iid in all_ids:
                max_drift = max(
                    max_drift,
                    abs(current_weights.get(iid, 0.0) - tracker.previous_target_weights.get(iid, 0.0)),
                )
            if tracker.previous_target_cash is not None:
                max_drift = max(max_drift, abs(current_cash_weight - tracker.previous_target_cash))

        w_vec = np.array(
            [current_weights.get(iid, 0.0) for iid in market_research.covariance.instrument_ids],
            dtype=np.float64,
        )
        port_var = float(w_vec @ market_research.covariance.covariance_matrix @ w_vec)
        realized_vol = float(np.sqrt(max(0.0, port_var)) * np.sqrt(TRADING_DAYS_PER_YEAR))

        effective_peak = max(tracker.peak_nav, nav)
        current_dd = float((effective_peak - nav) / effective_peak) if effective_peak > ZERO else 0.0
        max_dd = max(tracker.max_drawdown, current_dd)

        passive_breaches = evaluate_portfolio_rules(
            tracker.client, tracker.policy, portfolio, inst_map, price_map
        )

        triggers: list[TriggerReason] = []
        if (execution_day - live_start_day) % self.weekly_rebalance_days == 0:
            triggers.append(TriggerReason.SCHEDULED_WEEKLY)
        if tracker.previous_target_weights is not None and max_drift > self.drift_threshold:
            triggers.append(TriggerReason.DRIFT_THRESHOLD)
        if passive_breaches:
            # Trigger immediately if any breach is tradeable/remediable, or once for halted-only lock notice.
            has_remediable = any(
                v.instrument_id is None or inst_map[v.instrument_id].is_tradeable
                for v in passive_breaches
            )
            if has_remediable or tracker.halted_notified_day < snap.decision_day:
                triggers.append(TriggerReason.PASSIVE_BREACH)
                if not has_remediable:
                    tracker.halted_notified_day = snap.decision_day

        strategic = STRATEGIC_DEFAULTS[tracker.client.risk_profile]
        dd_level = 2 if current_dd >= strategic.drawdown_severe else (1 if current_dd >= strategic.drawdown_warning else 0)
        if dd_level > tracker.drawdown_alert_level:
            triggers.append(TriggerReason.DRAWDOWN_RISK)
        tracker.drawdown_alert_level = dd_level

        if snap.regime_changed:
            triggers.append(TriggerReason.REGIME_SHIFT)

        return MonitoringResult(
            client_id=tracker.client.client_id,
            decision_day=snap.decision_day,
            execution_day=execution_day,
            nav=nav,
            current_weights=current_weights,
            current_cash_weight=current_cash_weight,
            max_drift=max_drift,
            realized_volatility=realized_vol,
            current_drawdown=current_dd,
            max_drawdown=max_dd,
            passive_breaches=passive_breaches,
            triggers=tuple(triggers),
            should_invoke_graph=(len(triggers) > 0),
        )

    def run(
        self,
        market_feed: HistoricalMarketFeed | None = None,
        cohort: Sequence[tuple[ClientProfile, PolicyConstraints]] | None = None,
    ) -> SimulationResult:
        t_start = time.perf_counter()

        feed = market_feed or SyntheticMarketGenerator(
            MarketSimulationConfig(
                seed=self.seed,
                warmup_days=self.warmup_days,
                live_days=self.live_days,
            )
        ).generate()
        instruments = feed.instruments
        inst_map = {inst.instrument_id: inst for inst in instruments}
        all_snapshots = feed.all_snapshots()

        clients_and_policies = tuple(
            cohort if cohort is not None else generate_client_cohort(self.num_clients, seed=self.seed)
        )

        validator = Validator()
        ledger = Ledger(validator=validator)
        execution_engine = ExecutionEngine(validator=validator, ledger=ledger)
        market_agent = MarketResearchAgent()
        decision_graph = ClientDecisionGraph()

        trackers: dict[str, _ClientTracker] = {}
        for client, policy in clients_and_policies:
            ledger.open_account(client)
            trackers[client.client_id] = _ClientTracker(
                client=client,
                policy=policy,
                peak_nav=client.initial_capital,
            )

        ordered_ids = [c.client_id for c, _ in clients_and_policies]

        total_monitoring_evals = 0
        langgraph_invocations = 0
        total_retries = 0
        remediation_only_execs = 0
        noop_escalations = 0
        rejected_batches = 0
        validator_rejections = 0
        solver_fallbacks = 0
        passive_breach_client_days = 0

        graph_latencies_ms: list[float] = []
        exec_latencies_ms: list[float] = []
        committed_receipts: list[ValidationReceipt] = []
        compliance_events: list[ComplianceEventRecord] = []
        daily_nav_rows: list[dict[str, object]] = []

        live_start = feed.live_start_day
        live_end = feed.total_days

        # Equal-weight tradable market benchmark baseline at day (live_start - 1) close.
        bench_start_closes = all_snapshots[live_start - 1].close_map()
        bench_end_closes = all_snapshots[live_end - 1].close_map()
        bench_returns = [
            float(bench_end_closes[inst.instrument_id] / bench_start_closes[inst.instrument_id]) - 1.0
            for inst in instruments
        ]
        bench_total_return = float(np.mean(bench_returns))
        bench_ann_return = float((1.0 + bench_total_return) ** (TRADING_DAYS_PER_YEAR / max(1, live_end - live_start)) - 1.0)

        for d in range(live_start, live_end):
            # 1. Decision phase uses ONLY MarketView(as_of_day=d-1).
            market_view = feed.view(d - 1)
            market_research = market_agent.analyze(market_view)

            # 2. Pure-Python daily monitoring across all 50 clients + conditional LangGraph invocation.
            pending_intents: dict[str, tuple[object, bool]] = {}
            for cid in ordered_ids:
                tracker = trackers[cid]
                portfolio = ledger.get_portfolio(cid)
                mon = self._monitor_client(
                    tracker, portfolio, instruments, inst_map, market_research, d, live_start
                )
                total_monitoring_evals += 1
                if mon.passive_breaches:
                    passive_breach_client_days += 1

                if not mon.should_invoke_graph:
                    continue

                t_g0 = time.perf_counter()
                outcome = decision_graph.invoke(
                    client=tracker.client,
                    policy=tracker.policy,
                    portfolio=portfolio,
                    instruments=instruments,
                    market_research=market_research,
                    peak_nav=tracker.peak_nav,
                    max_drawdown_so_far=tracker.max_drawdown,
                )
                graph_latencies_ms.append((time.perf_counter() - t_g0) * 1000.0)
                langgraph_invocations += 1
                total_retries += outcome.retry_count
                solver_fallbacks += outcome.construction.allocation.solver_fallback_count

                if outcome.construction.is_feasible:
                    tracker.previous_target_weights = outcome.construction.target_weights
                    tracker.previous_target_cash = outcome.construction.target_cash_weight

                if outcome.escalated:
                    noop_escalations += 1
                    compliance_events.append(ComplianceEventRecord(
                        trading_day=d,
                        client_id=cid,
                        event_type="ESCALATED_NO_OP",
                        rule_ids=tuple(v.rule_id for v in outcome.compliance.violations) if outcome.compliance else (),
                        details=outcome.escalation_reason or "Escalated to NO_OP",
                    ))
                elif outcome.final_trade_intent.status == TradeIntentStatus.PROPOSED:
                    pending_intents[cid] = (outcome.final_trade_intent, outcome.final_trade_intent.is_remediation_only)

            # 3. Execution phase on day d using ACTUAL day-d open prices (never d-1 prices/receipts).
            day_d_snapshot = all_snapshots[d]
            exec_price_book = build_execution_price_book(day_d_snapshot)
            close_price_book = day_d_snapshot.to_price_book()
            close_price_map = close_price_book.price_map()

            for cid in ordered_ids:
                tracker = trackers[cid]
                if cid in pending_intents:
                    intent, is_rem_only = pending_intents[cid]
                    exec_out = execution_engine.execute_intent(
                        intent=intent,
                        client=tracker.client,
                        policy=tracker.policy,
                        instruments=instruments,
                        execution_price_book=exec_price_book,
                    )
                    exec_latencies_ms.append(exec_out.latency_ms)

                    if exec_out.status == ExecutionStatus.COMMITTED and exec_out.receipt is not None and exec_out.batch is not None:
                        committed_receipts.append(exec_out.receipt)
                        traded_notional = sum((o.quantity * o.reference_price for o in exec_out.batch.orders), ZERO)
                        tracker.total_traded_notional += traded_notional
                        tracker.total_costs += exec_out.receipt.estimated_costs.total_cost
                        tracker.trades_executed += len(exec_out.batch.orders)
                        if is_rem_only:
                            remediation_only_execs += 1
                            compliance_events.append(ComplianceEventRecord(
                                trading_day=d,
                                client_id=cid,
                                event_type="REMEDIATION_EXECUTED",
                                rule_ids=tuple(v.rule_id for v in exec_out.receipt.unresolved_passive_breaches),
                                details=f"Committed remediation-only batch {exec_out.batch.batch_id}",
                            ))
                    elif exec_out.status == ExecutionStatus.REJECTED:
                        rejected_batches += 1
                        validator_rejections += 1
                        compliance_events.append(ComplianceEventRecord(
                            trading_day=d,
                            client_id=cid,
                            event_type="VALIDATOR_REJECTED",
                            rule_ids=exec_out.rejection_reasons,
                            details=f"Rejected batch on execution day {d}; ledger unchanged",
                        ))

                # 4. Mark-to-market at day-d close.
                eod_portfolio = ledger.get_portfolio(cid)
                eod_nav = eod_portfolio.market_value(close_price_map)
                eod_nav_f = float(eod_nav)
                prev_nav_f = tracker.daily_navs[-1] if tracker.daily_navs else float(tracker.client.initial_capital)
                daily_ret = (eod_nav_f / prev_nav_f) - 1.0 if prev_nav_f > 0.0 else 0.0
                tracker.daily_navs.append(eod_nav_f)
                tracker.daily_returns.append(daily_ret)
                if eod_nav > tracker.peak_nav:
                    tracker.peak_nav = eod_nav
                dd = float((tracker.peak_nav - eod_nav) / tracker.peak_nav) if tracker.peak_nav > ZERO else 0.0
                if dd > tracker.max_drawdown:
                    tracker.max_drawdown = dd

                daily_nav_rows.append({
                    "trading_day": d,
                    "calendar_date": day_d_snapshot.calendar_date.isoformat() if day_d_snapshot.calendar_date else "",
                    "regime": day_d_snapshot.regime.value,
                    "client_id": cid,
                    "risk_profile": tracker.client.risk_profile.value,
                    "nav": round(eod_nav_f, 2),
                    "cash": float(eod_portfolio.cash),
                    "daily_return": round(daily_ret, 8),
                    "drawdown": round(dd, 6),
                    "portfolio_version": eod_portfolio.version,
                })

        # 5. Final end-of-run compliance & independent ledger invariant scan.
        final_close_map = all_snapshots[live_end - 1].close_map()
        scan_report = scan_ledger_invariants(ledger, clients_and_policies, instruments, committed_receipts)

        client_summaries: list[ClientPerformanceSummary] = []
        final_passive_total = 0
        num_live = live_end - live_start

        for cid in ordered_ids:
            tr = trackers[cid]
            init_f = float(tr.client.initial_capital)
            final_f = tr.daily_navs[-1]
            tot_ret = (final_f / init_f) - 1.0
            ann_ret = float((1.0 + tot_ret) ** (TRADING_DAYS_PER_YEAR / max(1, num_live)) - 1.0)
            rets_arr = np.asarray(tr.daily_returns, dtype=np.float64)
            ann_vol = float(np.std(rets_arr, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(rets_arr) > 1 else 0.0
            sharpe = (ann_ret - 0.035) / ann_vol if ann_vol > 1e-8 else 0.0
            avg_nav = float(np.mean(tr.daily_navs)) if tr.daily_navs else init_f
            turnover = float(tr.total_traded_notional) / (2.0 * avg_nav) if avg_nav > 0 else 0.0

            final_breaches = evaluate_portfolio_rules(
                tr.client, tr.policy, ledger.get_portfolio(cid), inst_map, final_close_map
            )
            final_passive_total += len(final_breaches)

            client_summaries.append(ClientPerformanceSummary(
                client_id=cid,
                risk_profile=tr.client.risk_profile.value,
                initial_nav=round(init_f, 2),
                final_nav=round(final_f, 2),
                total_return=tot_ret,
                annualized_return=ann_ret,
                annualized_volatility=ann_vol,
                sharpe_ratio=sharpe,
                max_drawdown=tr.max_drawdown,
                turnover=turnover,
                total_transaction_costs=float(tr.total_costs),
                trades_executed=tr.trades_executed,
                final_unresolved_passive_breaches=len(final_breaches),
            ))

        # Aggregate & risk-profile metrics
        agg_init = sum(s.initial_nav for s in client_summaries)
        agg_final = sum(s.final_nav for s in client_summaries)
        agg_tot_ret = (agg_final / agg_init) - 1.0 if agg_init > 0 else 0.0
        agg_ann_ret = float((1.0 + agg_tot_ret) ** (TRADING_DAYS_PER_YEAR / max(1, num_live)) - 1.0)

        agg_daily_navs = np.sum([trackers[cid].daily_navs for cid in ordered_ids], axis=0)
        agg_prev = np.concatenate([[agg_init], agg_daily_navs[:-1]])
        agg_daily_rets = (agg_daily_navs / agg_prev) - 1.0
        agg_ann_vol = float(np.std(agg_daily_rets, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(agg_daily_rets) > 1 else 0.0
        agg_sharpe = (agg_ann_ret - 0.035) / agg_ann_vol if agg_ann_vol > 1e-8 else 0.0
        agg_peaks = np.maximum.accumulate(agg_daily_navs)
        agg_max_dd = float(np.max((agg_peaks - agg_daily_navs) / agg_peaks))
        agg_avg_nav = float(np.mean(agg_daily_navs))
        total_traded = sum(float(trackers[cid].total_traded_notional) for cid in ordered_ids)
        total_costs = sum(s.total_transaction_costs for s in client_summaries)
        agg_turnover = total_traded / (2.0 * agg_avg_nav) if agg_avg_nav > 0 else 0.0

        rp_summary: dict[str, dict[str, float]] = {}
        for rp in RiskProfile:
            group = [s for s in client_summaries if s.risk_profile == rp.value]
            if not group:
                continue
            rp_summary[rp.value] = {
                "count": float(len(group)),
                "avg_total_return": float(np.mean([s.total_return for s in group])),
                "avg_annualized_return": float(np.mean([s.annualized_return for s in group])),
                "avg_annualized_volatility": float(np.mean([s.annualized_volatility for s in group])),
                "avg_sharpe_ratio": float(np.mean([s.sharpe_ratio for s in group])),
                "avg_max_drawdown": float(np.mean([s.max_drawdown for s in group])),
            }

        g_p50, g_p95, g_p99 = _latency_percentiles(graph_latencies_ms)
        e_p50, e_p95, e_p99 = _latency_percentiles(exec_latencies_ms)
        total_runtime_s = time.perf_counter() - t_start

        return SimulationResult(
            seed=self.seed,
            num_clients=len(clients_and_policies),
            warmup_days=feed.warmup_days,
            live_days=num_live,
            total_monitoring_evaluations=total_monitoring_evals,
            langgraph_invocations=langgraph_invocations,
            retry_count=total_retries,
            remediation_only_executions=remediation_only_execs,
            noop_escalations=noop_escalations,
            rejected_order_batches=rejected_batches,
            validator_rejections=validator_rejections,
            solver_fallback_count=solver_fallbacks,
            newly_executed_violations=scan_report.newly_executed_violations,
            executed_unsuitable_trades=scan_report.executed_unsuitable_trades,
            unresolved_passive_breaches_final=final_passive_total,
            passive_breach_client_days=passive_breach_client_days,
            receipt_coverage=scan_report.receipt_coverage,
            benchmark_total_return=bench_total_return,
            benchmark_annualized_return=bench_ann_return,
            aggregate_initial_nav=round(agg_init, 2),
            aggregate_final_nav=round(agg_final, 2),
            aggregate_total_return=agg_tot_ret,
            aggregate_annualized_return=agg_ann_ret,
            aggregate_sharpe_ratio=agg_sharpe,
            aggregate_max_drawdown=agg_max_dd,
            aggregate_turnover=agg_turnover,
            aggregate_transaction_costs=round(total_costs, 2),
            risk_profile_summary=rp_summary,
            graph_latency_ms_p50=g_p50,
            graph_latency_ms_p95=g_p95,
            graph_latency_ms_p99=g_p99,
            execution_latency_ms_p50=e_p50,
            execution_latency_ms_p95=e_p95,
            execution_latency_ms_p99=e_p99,
            total_runtime_seconds=total_runtime_s,
            invariant_scan=scan_report,
            client_summaries=tuple(client_summaries),
            daily_nav_history=tuple(daily_nav_rows),
            compliance_events=tuple(compliance_events),
            ledger=ledger,
            committed_receipts=tuple(committed_receipts),
        )


def export_simulation_outputs(result: SimulationResult, output_dir: str | Path) -> dict[str, Path]:
    """Write machine-readable JSON and CSV simulation artifacts to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_path = out / "simulation_report.json"
    summary_payload = {
        "seed": result.seed,
        "num_clients": result.num_clients,
        "warmup_days": result.warmup_days,
        "live_days": result.live_days,
        "financial": {
            "aggregate_initial_nav": result.aggregate_initial_nav,
            "aggregate_final_nav": result.aggregate_final_nav,
            "aggregate_total_return": result.aggregate_total_return,
            "aggregate_annualized_return": result.aggregate_annualized_return,
            "aggregate_sharpe_ratio": result.aggregate_sharpe_ratio,
            "aggregate_max_drawdown": result.aggregate_max_drawdown,
            "aggregate_turnover": result.aggregate_turnover,
            "aggregate_transaction_costs": result.aggregate_transaction_costs,
            "benchmark_total_return": result.benchmark_total_return,
            "benchmark_annualized_return": result.benchmark_annualized_return,
            "risk_profile_summary": result.risk_profile_summary,
        },
        "compliance": {
            "newly_executed_violations": result.newly_executed_violations,
            "executed_unsuitable_trades": result.executed_unsuitable_trades,
            "unresolved_passive_breaches_final": result.unresolved_passive_breaches_final,
            "passive_breach_client_days": result.passive_breach_client_days,
            "rejected_order_batches": result.rejected_order_batches,
            "retry_count": result.retry_count,
            "remediation_only_executions": result.remediation_only_executions,
            "noop_escalations": result.noop_escalations,
            "validator_rejections": result.validator_rejections,
            "receipt_coverage": result.receipt_coverage,
            "invariant_scan_passed": result.invariant_scan.passed,
            "journal_debits": str(result.invariant_scan.journal_debits),
            "journal_credits": str(result.invariant_scan.journal_credits),
        },
        "system": {
            "total_monitoring_evaluations": result.total_monitoring_evaluations,
            "langgraph_invocations": result.langgraph_invocations,
            "solver_fallback_count": result.solver_fallback_count,
            "graph_latency_ms_p50": result.graph_latency_ms_p50,
            "graph_latency_ms_p95": result.graph_latency_ms_p95,
            "graph_latency_ms_p99": result.graph_latency_ms_p99,
            "execution_latency_ms_p50": result.execution_latency_ms_p50,
            "execution_latency_ms_p95": result.execution_latency_ms_p95,
            "execution_latency_ms_p99": result.execution_latency_ms_p99,
            "total_runtime_seconds": result.total_runtime_seconds,
            "total_transactions": len(result.ledger.transactions),
            "total_journal_entries": len(result.ledger.journal_entries),
        },
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    clients_csv = out / "client_performance.csv"
    with clients_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "client_id", "risk_profile", "initial_nav", "final_nav", "total_return",
            "annualized_return", "annualized_volatility", "sharpe_ratio", "max_drawdown",
            "turnover", "total_transaction_costs", "trades_executed", "final_unresolved_passive_breaches",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cs in result.client_summaries:
            writer.writerow({k: getattr(cs, k) for k in fields})

    nav_csv = out / "daily_nav_history.csv"
    with nav_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "trading_day", "calendar_date", "regime", "client_id", "risk_profile",
            "nav", "cash", "daily_return", "drawdown", "portfolio_version",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result.daily_nav_history)

    tx_csv = out / "transactions.csv"
    with tx_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "transaction_id", "batch_id", "validation_receipt_id", "client_id",
            "portfolio_version", "instrument_id", "side", "quantity",
            "reference_price", "commission", "spread", "slippage", "cash_after",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for tx in result.ledger.transactions:
            writer.writerow({
                "transaction_id": tx.transaction_id,
                "batch_id": tx.batch_id,
                "validation_receipt_id": tx.validation_receipt_id,
                "client_id": tx.client_id,
                "portfolio_version": tx.portfolio_version,
                "instrument_id": tx.instrument_id,
                "side": tx.side.value,
                "quantity": str(tx.quantity),
                "reference_price": str(tx.reference_price),
                "commission": str(tx.commission),
                "spread": str(tx.spread),
                "slippage": str(tx.slippage),
                "cash_after": str(tx.cash_after),
            })

    comp_csv = out / "compliance_events.csv"
    with comp_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = ["trading_day", "client_id", "event_type", "rule_ids", "details"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for ev in result.compliance_events:
            writer.writerow({
                "trading_day": ev.trading_day,
                "client_id": ev.client_id,
                "event_type": ev.event_type,
                "rule_ids": ";".join(ev.rule_ids),
                "details": ev.details,
            })

    return {
        "summary_json": summary_path,
        "client_performance_csv": clients_csv,
        "daily_nav_history_csv": nav_csv,
        "transactions_csv": tx_csv,
        "compliance_events_csv": comp_csv,
    }

