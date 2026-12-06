# Yubi Engineering Campus Challenge — Problem 5 Submission

> **Verification Status**: Local Python `3.14.6` suite (`85` tests), `requirements.lock` hash verification (`50` packages), and `9` multi-seed/stress runs pass. `make run` ([Makefile](Makefile) + [Dockerfile](Dockerfile)) could not be executed here because Docker Engine and `make` are absent on this host.

## 1. Problem Definition & Solution Approach
Design an auditable autonomous portfolio management system governing 50 heterogeneous client accounts across 14 tradable assets over 500 live days (after 60 warm-up days) under regime shifts without violating suitability, concentration, liquidity, look-ahead, or accounting invariants.

Our solution separates multi-agent quantitative decision-making from a deterministic, fail-closed safety kernel:
- **Stage 1 Safety Kernel**: Immutable `Decimal` Pydantic models, `ExecutionCostModel`, compliance `Validator` issuing single-use SHA-256 `ValidationReceipt`s, and double-entry `Ledger`.
- **Stage 2 Market & Quant Engine**: 14-instrument universe, 3-regime `SyntheticMarketGenerator` (560 bars) + `CSVMarketLoader`, temporal `MarketView(as_of_day=t)`, `EWMACovarianceEngine`, 3-tier `RiskEnvelope`, and SLSQP `PortfolioAllocationOptimizer` with verified HiGHS LP fallback.
- **Stage 3–4 Autonomous Workflow**: Shared daily `MarketResearchAgent`, pure-Python monitoring for all 50 clients, trigger-gated LangGraph `ClientDecisionGraph` (`RiskManagementAgent`, `PortfolioConstructionAgent`, `RebalancingAgent`, `ComplianceAgent`), next-day open `ExecutionEngine`, and canonical `make run` entrypoint.

## 2. Architecture, Mathematics & Algorithms
- **Regime-Switching Simulation**: 3-state Markov chain (`NORMAL`, `RATE_SHOCK`, `CRASH`) with Cholesky-validated correlation matrices and correlated log-returns $r_t = \mu_s + \operatorname{diag}(\sigma_s) L_s \epsilon_t + J_t$ under step-by-step `numpy.random.default_rng(seed)` for prefix invariance.
- **EWMA Covariance**: $\Sigma_t = \lambda\Sigma_{t-1} + (1-\lambda)r_t r_t^T$ ($\lambda=0.94$) with diagonal shrinkage $\Sigma_{\text{reg}} = (1-\alpha)\Sigma_{\text{EWMA}} + \alpha\operatorname{diag}(\Sigma_{\text{EWMA}})$ ($\alpha=0.10$), zero-volatility floor, and Cholesky PD checks.
- **SLSQP Optimizer**: Over $x = [w, w_{\text{cash}}] \in \mathbb{R}^{N+1}$, minimizes
  $$\frac{1}{2}x^T \Sigma_{\text{full}} x - \gamma_c \mu_{\text{full}}^T x + \lambda_{\text{tc}}\|x - x_{\text{prev}}\|_2^2$$
  with analytical gradients, shrunk historical returns, `Level 1 > Level 2 > Level 3` envelope constraints, and variance ceiling $\sigma_{\text{ceil}}^2 - x^T \Sigma_{\text{full}} x \ge 0$.
- **Bounded Retries**: Initial proposal → Retry 1 (violation-guided trim/re-net) → Retry 2 (remediation-only sells) → Terminal `NO_OP` escalation (`max_retries=2`, `recursion_limit=20`).

## 3. Invariants, Concurrency & Edge Cases
- **No Look-Ahead**: Decisions on day `d` access only `MarketView(as_of_day=d-1)`; execution uses actual day-`d` open prices with a fresh `ValidationReceipt` (never carried from `d-1`).
- **Adversarial & Edge Cases**: Halted holdings lock without forced sales; invalid `model_construct()` inputs fail pre-cost checks; restricted/unsuitable/oversized/stale/forged/duplicate batches leave `Ledger` untouched; solver failures use verified LP fallback or `NO_OP`.
- **Concurrency & Audit**: `Ledger` uses `RLock`, single-use receipts, NAV conservation, and balanced debits = credits. Post-run scanner reconstructs all 50 accounts with 100% receipt coverage.

## 4. Measured Benchmarks (`Python 3.14.6`, Windows `yubi/`)
All simulations are synthetic (not live returns). Across **4 seeds (`42, 7, 101, 2026`)** and **5 stress scenarios** (Normal, Rate Shock, Crash/Liquidity Squeeze, 20-Day Negative Equity Streak, Correlation Spike) at `50` clients × `500` live days:
- **Runtime**: `64.63s–128.28s` (`seed=42`: `86.69s` CLI, all `< 180s`; containerized `make run` unmeasured locally).
- **Seed 42 Baseline**: NAV `$40.22M → $39.06M` (`-2.86%` vs. `-14.09%` benchmark), `2.97%` AnnVol, `6.36%` MaxDD, `0.60x` turnover, `$81.4k` costs; `25,000` monitoring evals, `6,698` LangGraph calls (`p50=10.62ms`, `p95=15.14ms`, `p99=18.12ms`).
- **Stress Range**: Returns `-5.06%` to `+3.17%`, MaxDD `2.65%–6.36%`, `0` newly executed violations, `0` unsuitable trades, `0` fallbacks, `100%` receipt coverage, invariant scan `True`.

## 5. Trade-offs & 10× Scalability (`500` Clients)
- **Trigger-Gated LangGraph**: Pure-Python daily monitoring avoids ~73–80% unnecessary graph calls.
- **10× Scaling**: Shared `MarketResearchAgent` runs once/day ($O(1)$ in clients). Monitoring and `ClientDecisionGraph` (500 clients) parallelize across worker processes, while `Ledger.commit` serializes sequentially (`~1.23ms` p50) or shards by `client_id` until pro-rata liquidity clearing is added.

## 6. AI Assistance Audit Log
- **Usage**: Assisted Stage 1 integration/hardening, Stage 2 quant/data modules, Stage 3 agents/LangGraph/simulator, and Stage 4 stress/adversarial/lockfile verification.
- **Flawed AI Output #1 (Compliance Bypass)**: Initial `compare_pre_post_violations` skipped `WEIGHT_CAP_RULES` in `post_map` when another passive breach existed, permitting fee-induced new concentration breaches as `UNRESOLVED_PASSIVE`. **Correction**: Enforced `post_map` for all `prior is None` breaches (`classification="EXECUTION_COST"`) with regression tests.
- **Flawed AI Output #2 (Circular Import & Test Scope)**: Importing `simulator` in `engine/__init__.py` caused a circular import with `market_agent`, and Hypothesis failed on function-scoped pytest fixtures. **Correction**: Used lazy `__getattr__` in `engine/__init__.py` and per-example context in Hypothesis tests.
