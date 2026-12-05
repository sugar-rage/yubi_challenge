# Yubi Autonomous Portfolio Manager — Stage 1

Stage 1 implements the deterministic financial safety core only. It does not yet include market simulation, allocation optimization, agents, LangGraph, dashboard, or cross-client liquidity clearing.

## Included

- Immutable Pydantic domain models using `Decimal` for money and quantities.
- Client risk profile and a YAML-driven policy factory.
- Instrument metadata including asset class, sector, liquidity tier, risk tier, and active/halted/suspended status.
- Cash stored separately from non-cash positions.
- Versioned portfolio state and price books.
- Full order-batch validation, sells processed before buys, transaction-cost estimation, and fail-closed behavior.
- Compliance checks for restricted instruments/classes, risk-tier suitability, halted/suspended instruments, cash/liquidity floors, instrument concentration, asset-class bands, minimum notional, turnover, stale prices, stale policy versions, and stale portfolio versions.
- Structured `Violation` objects and immutable `ValidationReceipt` objects, including a separate `unresolved_passive_breaches` field so accepted remediation never hides remaining breaches.
- SHA-256 digest binds client ID, portfolio version, policy version, batch ID, price-book day, orders, and estimated costs.
- Ledger verifies receipt issuance, digest, costs, current state, policy version, order constraints, post-trade invariants, and NAV conservation before atomic commit.
- Every trade produces balanced double-entry journal lines for asset/cash movement and transaction-cost expense; debits must equal credits before the portfolio is committed.
- Ledger accepts each receipt only once.
- Approved remediation receipts separately retain unresolved passive breaches; a successful remediation is never misreported as a fully breach-free portfolio.
- A client may sell down an existing restricted or unsuitable holding for remediation, but may not add to it; halted/suspended instruments remain non-tradeable on both sides.

## Run

From the project root:

```powershell
python -m pip install -r requirements-stage1.txt
python -m pytest -q
```

The deterministic generated-property fallback runs 100 randomized cases. An optional Hypothesis property test is included and is skipped when Hypothesis is not installed. The build environment used for this package had no network access, so Hypothesis could not be installed here.
```

## Stage 1 usage sketch

```python
from datetime import date
from decimal import Decimal

from src.config import build_default_policy
from src.engine.ledger import Ledger
from src.engine.validator import Validator
from src.models import (
    AssetClass, ClientProfile, Instrument, LiquidityTier, PriceBook,
    PriceQuote, RiskProfile, Order, OrderBatch,
)

client = ClientProfile(
    client_id="C001", risk_profile=RiskProfile.MODERATE,
    investment_horizon_years=8, initial_capital=Decimal("100000"),
    investment_goal="Long-term growth",
)
policy = build_default_policy(client, effective_date=date(2026, 12, 1))
instrument = Instrument(
    instrument_id="EQ_LARGE", name="Broad Equity ETF", asset_class=AssetClass.EQUITY,
    sector="broad_market", liquidity_tier=LiquidityTier.HIGH, risk_tier=3,
)
price_book = PriceBook(as_of_day=0, quotes=(
    PriceQuote(instrument_id="EQ_LARGE", price=Decimal("100"), as_of_day=0),
))
validator = Validator()
ledger = Ledger(validator=validator)
portfolio = ledger.open_account(client)
batch = OrderBatch(
    batch_id="B001", client_id=client.client_id,
    base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
    price_book_day=price_book.as_of_day,
    orders=(Order(instrument_id="EQ_LARGE", side="buy", quantity=Decimal("20"), reference_price=Decimal("100")),),
)
receipt = validator.validate(batch, client, policy, portfolio, (instrument,), price_book)
if receipt.approved:
    updated = ledger.commit(batch, receipt, client, policy, (instrument,), price_book)
```

## Safety notes and limitations

- The SHA-256 digest is an integrity binding, not a signature against an attacker who can execute arbitrary code in the same Python process. The in-process validator receipt registry additionally prevents callers from constructing or replaying arbitrary receipt objects through the normal ledger API.
- The ledger is in-memory and single-process. Durable storage, crash recovery, and distributed consensus are not Stage 1 scope.
- The execution cost model is a deterministic simulation estimate, not a live-market execution model.
- Passive-breach remediation is permitted only where no new breach is introduced, no existing breach is worsened, and at least one pre-existing breach is strictly reduced.
- If pre-existing breaches remain, they remain visible in the result; the system does not claim the portfolio is fully compliant merely because a batch was accepted.
- Current policy defaults are illustrative simulation assumptions, not financial advice.
