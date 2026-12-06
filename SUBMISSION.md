# Yubi Engineering Campus Challenge â€” Problem 5: Autonomous Portfolio Management System

**Candidate Name:** LOKESH M
**Institution & Roll Identifier:** VIT Vellore | 23BCE2132
**GitHub Repository:** https://github.com/sugar-rage/yubi_challenge
**Target Commit Hash:** d5e734babc0e55056e29385477bf0908aaab4186
**Branch:** stage2-market-quant

**Verification Status:** Python 3.14.6 compilation successful; 85 tests passed. Dependency lock contains 50 pinned packages with hashes. Nine multi-seed/stress simulations passed. GitHub Actions successfully built and executed the canonical Docker command `timeout 180s make run` in 91.80 seconds (180-second limit).

## 1. Problem Definition

Design an auditable autonomous portfolio management system governing 50 heterogeneous client accounts across 14 tradable assets and 500 live trading days, following 60 warm-up days. The system must adapt to market regime changes while enforcing suitability, concentration, liquidity, accounting and temporal integrity constraints.

## 2. Solution Approach with Use Case

1. Client profiles and investment constraints initialize individual portfolios.
2. Market Research generates a shared market view and identifies market conditions.
3. Pure-Python monitoring evaluates all accounts daily.
4. Triggered accounts enter a LangGraph workflow involving risk management, portfolio construction, rebalancing and compliance agents.
5. A deterministic validator checks the proposed order batch before execution.
6. Approved orders execute using next-day opening prices, with fresh validation receipts.
7. The ledger records transactions and produces auditable portfolio and compliance reports.

Decision trade-off: LLM-driven execution was avoided. Quantitative agents propose decisions, while deterministic Python validation controls execution. This prioritizes reproducibility and safety over unrestricted agent autonomy.

## 3. User Interface Design

The system provides a command-line execution interface through `make run`. It produces machine-readable JSON simulation reports and CSV client-performance and compliance-event reports. A graphical interface is not implemented because the challenge focuses on backend portfolio orchestration, quantitative processing and compliance verification.

## 4. System Architecture & Technical Approach

- **Safety Kernel:** Immutable Pydantic models, Decimal accounting, execution-cost estimation, compliance validator, SHA-256 single-use validation receipts and double-entry ledger.
- **Market Engine:** A seeded three-regime Markov market generator, 14-instrument universe, CSV adapter and temporally restricted MarketView.
- **Quant Engine:** EWMA covariance with lambda = 0.94 and diagonal shrinkage alpha = 0.10.
- **Optimization:** SLSQP portfolio optimizer with analytical gradients, turnover penalty, risk-envelope constraints and verified deterministic HiGHS LP fallback.
- **Workflow:** Trigger-gated LangGraph orchestration with separate research, risk, portfolio, rebalancing and compliance agents.

The portfolio objective combines estimated risk, expected return and quadratic turnover penalty. The three-level Risk Envelope preserves hard client restrictions above dynamic risk controls and soft strategic bands.

## 5. Invariants, Concurrency & Edge Conditions

- Decisions on day d use data available through day d-1; execution occurs at day d opening prices.
- Every execution requires a fresh validation receipt.
- Rejected batches never mutate the ledger.
- Negative cash, invalid holdings, restricted purchases and unsuitable trades are rejected.
- Atomic ledger commits, single-use receipts, NAV conservation and balanced double-entry accounting are enforced.
- Tests cover stale prices, forged receipts, duplicate/conflicting orders, NaN/infinite quantities, halted instruments, solver failures and out-of-sample CSV data.
- Ledger synchronization uses RLock.

## 6. Empirical Benchmarks & Performance Metrics

Environment: Python 3.14.6; Docker image `python:3.14.6-slim`; seeded synthetic market data; 50 clients; 14 assets; 60 warm-up and 500 live days.

- 85 automated tests passed; nine multi-seed/stress runs completed.
- Docker build and canonical simulation: 91.80 seconds.
- 25,000 daily client-monitoring evaluations and 6,698 LangGraph calls.
- Graph latency: p50 10.62 ms, p95 15.14 ms, p99 18.12 ms.
- Seed 42: portfolio return -2.86%, benchmark return -14.09%, annualized volatility 2.97%, maximum drawdown 6.36%, Sharpe ratio -1.666 and transaction costs $81,410.18.
- Stress-run returns ranged from -5.06% to +3.17%.
- All nine runs recorded zero newly executed violations, zero unsuitable trades and 100% receipt coverage.

All returns are synthetic simulation results, not live investment performance.

## 7. Trade-Off Analysis & Scalability Limits

Trigger-gated LangGraph reduces unnecessary orchestration; shared market research runs once per day. At 10Ã— scale (500 clients), monitoring and client workflows can be distributed across worker processes. Sequential ledger commits and shared-liquidity coordination become bottlenecks. Proposed remediation includes client-partitioned processing, centralized transaction coordination and pro-rata market-volume clearing. Shared cross-client volume clearing is not currently implemented.

## 8. AI Assistance Audit Log

**Tools used:** Gemini Antigravity with Gemini 4 Carbon for implementation, Claude and Gemini Neon for architecture/code review, and ChatGPT for development and technical review.

**Flawed output 1 â€” Compliance classification:** AI-generated logic skipped weight-cap rules in post-execution violation comparison when an existing passive breach existed. This could misclassify a new fee-induced concentration breach. The fix enforced checks for all rules and added regression tests.

**Flawed output 2 â€” Circular imports and test scope:** An eager simulator export caused a circular import, while a Hypothesis test reused a function-scoped fixture. The fixes used lazy `__getattr__` exports and created a fresh context for each generated example.
