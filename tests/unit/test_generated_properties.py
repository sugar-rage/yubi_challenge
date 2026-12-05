"""Deterministic property-style checks; Hypothesis can be layered on later."""
import random
from decimal import Decimal

from src.engine.ledger import Ledger, LedgerError
from src.engine.validator import Validator
from src.models import Order, OrderBatch, OrderSide


def test_randomized_buy_batches_never_commit_negative_cash(client, policy, instruments, price_book):
    rng = random.Random(20261206)
    for index in range(100):
        validator = Validator()
        ledger = Ledger(validator=validator)
        portfolio = ledger.open_account(client)
        quantity = Decimal(rng.randint(1, 1500))
        batch = OrderBatch(
            batch_id=f"PROP-{index}", client_id=client.client_id,
            base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
            price_book_day=price_book.as_of_day,
            orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.BUY,
                          quantity=quantity, reference_price=Decimal("100")),),
        )
        receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
        if receipt.approved:
            updated = ledger.commit(batch, receipt, client, policy, instruments, price_book)
            assert updated.cash >= Decimal("0")
            assert all(holding.quantity >= Decimal("0") for holding in updated.holdings)
            old_nav = portfolio.market_value(price_book.price_map())
            new_nav = updated.market_value(price_book.price_map())
            assert new_nav == old_nav - receipt.estimated_costs.total_cost
        else:
            try:
                ledger.commit(batch, receipt, client, policy, instruments, price_book)
            except LedgerError:
                pass
            assert ledger.get_portfolio(client.client_id).version == 0
            assert ledger.transactions == ()


def test_receipt_digest_is_deterministic_for_identical_inputs(client, policy, portfolio, instruments, price_book):
    batch = OrderBatch(
        batch_id="SAME-BATCH", client_id=client.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="20", reference_price="100"),),
    )
    validator = Validator()
    first = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    second = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert first.digest == second.digest
    assert first.receipt_id == second.receipt_id
