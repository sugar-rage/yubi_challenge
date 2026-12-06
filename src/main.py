from __future__ import annotations

import argparse
from pathlib import Path

from src.engine.simulator import PortfolioSimulator, export_simulation_outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Yubi Autonomous Portfolio Manager 50-client × 500-day simulation."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--clients", type=int, default=50, help="Number of managed clients (default: 50)")
    parser.add_argument("--warmup-days", type=int, default=60, help="Historical warm-up days (default: 60)")
    parser.add_argument("--days", type=int, default=500, help="Live trading days (default: 500)")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory for JSON/CSV reports")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sim = PortfolioSimulator(
        seed=args.seed,
        num_clients=args.clients,
        warmup_days=args.warmup_days,
        live_days=args.days,
    )
    result = sim.run()
    artifacts = export_simulation_outputs(result, Path(args.output_dir))

    print("=== YUBI AUTONOMOUS PORTFOLIO MANAGER — STAGE 3 REPORT ===")
    print(f"Seed: {result.seed} | Clients: {result.num_clients} | Warm-up: {result.warmup_days}d | Live: {result.live_days}d")
    print(f"Total Runtime: {result.total_runtime_seconds:.2f}s")
    print("")
    print("--- Financial Summary ---")
    print(f"Aggregate Initial NAV:    ${result.aggregate_initial_nav:,.2f}")
    print(f"Aggregate Final NAV:      ${result.aggregate_final_nav:,.2f}")
    print(f"Aggregate Total Return:   {result.aggregate_total_return:.2%}")
    print(f"Aggregate Ann. Return:    {result.aggregate_annualized_return:.2%}")
    print(f"Aggregate Sharpe Ratio:   {result.aggregate_sharpe_ratio:.3f}")
    print(f"Aggregate Max Drawdown:   {result.aggregate_max_drawdown:.2%}")
    print(f"Aggregate Turnover:       {result.aggregate_turnover:.2f}x")
    print(f"Transaction Costs:        ${result.aggregate_transaction_costs:,.2f}")
    print(f"Equal-Weight Benchmark:   {result.benchmark_total_return:.2%} (Ann: {result.benchmark_annualized_return:.2%})")
    print("")
    print("--- Risk Profile Comparison ---")
    for rp, stats in result.risk_profile_summary.items():
        print(
            f"  {rp:<12} n={int(stats['count']):2d} | Ret={stats['avg_total_return']:.2%} | "
            f"AnnVol={stats['avg_annualized_volatility']:.2%} | Sharpe={stats['avg_sharpe_ratio']:.3f} | "
            f"MaxDD={stats['avg_max_drawdown']:.2%}"
        )
    print("")
    print("--- Compliance & Invariants ---")
    print(f"Newly Executed Violations:      {result.newly_executed_violations}")
    print(f"Executed Unsuitable Trades:     {result.executed_unsuitable_trades}")
    print(f"Unresolved Passive Breaches:    {result.unresolved_passive_breaches_final} (client-days={result.passive_breach_client_days})")
    print(f"Rejected Order Batches:         {result.rejected_order_batches}")
    print(f"Retries / Remediation / NO_OP:  {result.retry_count} / {result.remediation_only_executions} / {result.noop_escalations}")
    print(f"Receipt Coverage:               {result.receipt_coverage:.2%}")
    print(f"Post-Run Invariant Scan Passed: {result.invariant_scan.passed}")
    print("")
    print("--- System Benchmarks ---")
    print(f"Daily Monitoring Evaluations:   {result.total_monitoring_evaluations}")
    print(f"LangGraph Invocations:          {result.langgraph_invocations}")
    print(f"Solver Fallbacks:               {result.solver_fallback_count}")
    print(
        f"Graph Latency (ms):             p50={result.graph_latency_ms_p50:.2f}, "
        f"p95={result.graph_latency_ms_p95:.2f}, p99={result.graph_latency_ms_p99:.2f}"
    )
    print(
        f"Execution Latency (ms):         p50={result.execution_latency_ms_p50:.2f}, "
        f"p95={result.execution_latency_ms_p95:.2f}, p99={result.execution_latency_ms_p99:.2f}"
    )
    print(f"Saved outputs to: {Path(args.output_dir).resolve()}")
    for key, path in artifacts.items():
        print(f"  - {key}: {path.name}")
    return 0 if result.invariant_scan.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

