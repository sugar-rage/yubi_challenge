# Yubi Autonomous Portfolio Manager

Autonomous multi-client portfolio management system built for the **Yubi Engineering Campus Challenge (Problem 5)**.

## System Architecture

1. **Stage 1 — Deterministic Financial Safety Core**:
   - Immutable `Decimal`-backed domain models (`src/models/`): `ClientProfile`, `PolicyConstraints`, `Instrument`, `PortfolioState`, `PriceBook`, `OrderBatch`, `ValidationReceipt`, `Transaction`, `JournalEntry`.
   - `ExecutionCostModel` (`src/engine/costs.py`): commission, liquidity-tiered half-spread, and size-dependent linear slippage.
   - `Validator` (`src/engine/validator.py`) & `rules.py`: fail-closed compliance checks, passive-breach remediation rules, and SHA-256 `ValidationReceipt` issuance.
   - `Ledger` (`src/engine/ledger.py`): single-use receipt consumption, atomic invariant verification, NAV conservation, and balanced double-entry accounting.

2. **Stage 2 — Market Simulation & Quantitative Engine**:
   - 14-instrument diversified universe (`src/data/instrument_universe.py`; cash represented via `PortfolioState.cash`).
   - `MarketDataFeed` (`src/data/market_feed.py`), 3-regime synthetic generator (`src/data/generator.py`: `60` warm-up + `500` live = `560` days), and validated CSV loader (`src/data/csv_loader.py`).
   - `MarketView(as_of_day=t)` (`src/models/market.py`) isolating agents from future observations.
   - `EWMACovarianceEngine` (`src/engine/covariance.py`): EWMA (`lambda=0.94`), diagonal shrinkage (`alpha=0.10`), and Cholesky PD safeguards.
   - `build_risk_envelope` (`src/engine/risk_envelope.py`): strict `Level 1 > Level 2 > Level 3` constraint precedence.
   - `PortfolioAllocationOptimizer` (`src/engine/allocation.py`): SLSQP with analytical gradients, shrunk historical returns, quadratic turnover penalty, and verified HiGHS LP / inverse-volatility fallback.

3. **Stage 3 — Multi-Agent Workflow, Execution & 50-Client Simulation**:
   - **Market Research Agent** (`src/agents/market_agent.py`): runs once per day on `MarketView(d-1)` to share regime, covariance, and expected returns across all clients.
   - **Risk Management Agent** (`src/agents/risk_agent.py`): computes realized volatility, drawdown, passive breaches, halted-holding locks, and client `RiskEnvelope`.
   - **Portfolio Construction Agent** (`src/agents/portfolio_agent.py`): runs the verified SLSQP optimizer + fallback.
   - **Rebalancing Agent** (`src/agents/rebalancing_agent.py`): generates netted `TradeIntent`s with drift/dust filtering, cost awareness, and deterministic violation-guided retries.
   - **Compliance Agent** (`src/agents/compliance_agent.py`): performs dry-run decision-day validation and produces `StructuredViolation` remediation guidance.
   - **LangGraph Workflow** (`src/workflow/graph.py`): thin `StateGraph` (`ClientDecisionGraph`) with explicit `recursion_limit=20` and max 2 retries (Initial → Retry 1 trim/re-net → Retry 2 remediation-only → Terminal `NO_OP` escalation).
   - **Execution Engine & Simulator** (`src/engine/execution.py`, `src/engine/simulator.py`): pure-Python daily monitoring across 50 clients, trigger-gated LangGraph invocation, next-day `open` execution with fresh Stage 1 receipts, and independent post-run invariant scanning.

## Daily Monitoring & `t → t+1` Execution Timing

For each live day `d = 60 .. 559`:
1. Decisions observe ONLY `MarketView(as_of_day=d-1)` (prior close).
2. All 50 clients undergo fast pure-Python monitoring (`25,000` evaluations).
3. `ClientDecisionGraph` runs **only** when triggered: weekly schedule (every 5 days), allocation drift `> 2.5%`, passive compliance breach, drawdown threshold crossing, or market regime shift.
4. Proposed `TradeIntent`s are converted on day `d` using actual day-`d` `open` prices (`build_execution_price_book`), revalidated via `Validator.validate` for a fresh receipt, and committed atomically via `Ledger.commit`.
5. Portfolios are marked to market at day-`d` close.

## Installation

Using the existing `yubi` virtual environment (Python `3.14.6`) with hash-verified lockfile [requirements.lock](requirements.lock) (or direct pins in [requirements.txt](requirements.txt)):

```powershell
.\yubi\Scripts\python.exe -m pip install --no-deps --require-hashes --only-binary :all: -r requirements.lock
```

## Canonical One-Command Execution (`make run`)

The canonical challenge execution command builds the Docker image ([Dockerfile](Dockerfile)), runs the complete 50-client × 500-day simulation inside the container (`--seed 42 --output-dir /app/outputs`), persists outputs to `outputs/`, and propagates the application exit status:

```bash
make run
```

Additional Makefile targets: `make build`, `make test`, `make clean`.

## CLI Execution Flow & Local Commands

Running `python -m src.main` executes:
1. Synthetic market generation (`60` warm-up + `500` live days across `14` instruments).
2. Initialization of `50` distinct `ClientProfile`s and `Ledger` accounts.
3. Daily monitoring (`25,000` evaluations) + trigger-gated `ClientDecisionGraph` invocations (`d - 1` close) + next-day `open` execution (`d`) + `Validator` / `Ledger` commits.
4. Independent post-run ledger invariant scan (`scan_ledger_invariants`) and artifact export (`export_simulation_outputs`).

Run locally in `yubi/` (`--seed 42`):

```powershell
.\yubi\Scripts\python.exe -m src.main --seed 42 --output-dir outputs
```

Optional CLI flags: `--clients` (default `50`), `--warmup-days` (default `60`), `--days` (default `500`).

Generated artifacts in `outputs/`:
- `simulation_report.json` (financial, compliance, and system benchmarks)
- `client_performance.csv` (per-client NAV, return, Sharpe, drawdown, turnover, costs)
- `daily_nav_history.csv` (25,000 daily client NAV & drawdown rows)
- `transactions.csv` (all committed transactions with `validation_receipt_id`)
- `compliance_events.csv` (remediations, rejections, and escalations)

Compile check and full test suite:

```powershell
.\yubi\Scripts\python.exe -m compileall -q src tests
.\yubi\Scripts\python.exe -m pytest -v
```

## Simulation Scope & Disclaimer

All prices, regimes, transaction costs, and portfolio returns produced by this repository are **synthetic simulation results** generated for deterministic verification of safety and quantitative logic. They do not represent live market liquidity, brokerage execution, or financial advice.

Stage 1 reference documentation is preserved in [README_STAGE1.md](README_STAGE1.md).
