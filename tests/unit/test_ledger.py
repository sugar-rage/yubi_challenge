from decimal import Decimal

import pytest

from src.engine.ledger import Ledger, LedgerError
from src.engine.validator import Validator
from src.models import Order, OrderBatch, OrderSide


def make_batch(portfolio, policy, price_book):
    return OrderBatch(
        batch_id="B-LEDGER-1", client_id=portfolio.client_id,
        base_portfolio_version=portfolio.version, policy_version=policy.policy_version,
        price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side=OrderSide.BUY, quantity="20", reference_price="100"),),
    )


def test_valid_receipt_commits_atomically(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    batch = make_batch(initial, policy, price_book)
    receipt = validator.validate(batch, client, policy, initial, instruments, price_book)
    assert receipt.approved

    committed = ledger.commit(batch, receipt, client, policy, instruments, price_book)
    assert committed.version == 1
    assert committed.quantity_of("EQ_LARGE") == Decimal("20")
    assert committed.cash == receipt.projected_cash
    assert len(ledger.transactions) == 1
    assert ledger.transactions[0].validation_receipt_id == receipt.receipt_id
    assert ledger.transactions[0].transaction_id  # deterministic from receipt + order index
    debits = sum((entry.debit for entry in ledger.journal_entries), Decimal("0"))
    credits = sum((entry.credit for entry in ledger.journal_entries), Decimal("0"))
    assert debits == credits


def test_modified_receipt_is_rejected(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    batch = make_batch(initial, policy, price_book)
    receipt = validator.validate(batch, client, policy, initial, instruments, price_book)
    forged = receipt.model_copy(update={"digest": "0" * 64})
    with pytest.raises(LedgerError, match="not issued|altered"):
        ledger.commit(batch, forged, client, policy, instruments, price_book)
    assert ledger.get_portfolio(client.client_id).version == 0
    assert ledger.transactions == ()


def test_receipt_cannot_be_replayed(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    batch = make_batch(initial, policy, price_book)
    receipt = validator.validate(batch, client, policy, initial, instruments, price_book)
    ledger.commit(batch, receipt, client, policy, instruments, price_book)
    with pytest.raises(LedgerError):
        ledger.commit(batch, receipt, client, policy, instruments, price_book)


def test_rejected_batch_never_mutates_ledger(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    batch = OrderBatch(
        batch_id="B-REJECT", client_id=client.client_id,
        base_portfolio_version=0, policy_version=policy.policy_version, price_book_day=0,
        orders=(Order(instrument_id="RISKY_COM", side="buy", quantity="20", reference_price="50"),),
    )
    receipt = validator.validate(batch, client, policy, initial, instruments, price_book)
    assert not receipt.approved
    with pytest.raises(LedgerError, match="rejected"):
        ledger.commit(batch, receipt, client, policy, instruments, price_book)
    assert ledger.get_portfolio(client.client_id).version == 0
    assert ledger.transactions == ()


def test_stale_receipt_is_rejected_after_first_commit(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    first_batch = make_batch(initial, policy, price_book)
    first_receipt = validator.validate(first_batch, client, policy, initial, instruments, price_book)
    ledger.commit(first_batch, first_receipt, client, policy, instruments, price_book)
    with pytest.raises(LedgerError, match="stale portfolio version|not issued"):
        ledger.commit(first_batch, first_receipt, client, policy, instruments, price_book)


def test_full_position_sale_removes_zero_holding(client, policy, instruments, price_book):
    from src.models import Holding, PortfolioState

    validator = Validator()
    ledger = Ledger(validator=validator)
    portfolio = ledger.open_account(
        client, initial_cash=Decimal("80000"),
        initial_holdings=(Holding(instrument_id="EQ_LARGE", quantity=Decimal("200")),),
    )
    batch = OrderBatch(
        batch_id="SELL-ALL", client_id=client.client_id, base_portfolio_version=0,
        policy_version=policy.policy_version, price_book_day=price_book.as_of_day,
        orders=(Order(instrument_id="EQ_LARGE", side="sell", quantity="200", reference_price="100"),),
    )
    receipt = validator.validate(batch, client, policy, portfolio, instruments, price_book)
    assert receipt.approved
    updated = ledger.commit(batch, receipt, client, policy, instruments, price_book)
    assert updated.holdings == ()
    assert updated.cash == Decimal("99898.00")


def test_ledger_rejects_duplicate_instrument_catalog_and_turnover_violation(client, policy, instruments, price_book):
    validator = Validator()
    ledger = Ledger(validator=validator)
    initial = ledger.open_account(client)
    batch = make_batch(initial, policy, price_book)
    receipt = validator.validate(batch, client, policy, initial, instruments, price_book)
    assert receipt.approved

    # Duplicate instrument IDs in catalog must fail in Ledger independently.
    with pytest.raises(LedgerError, match="duplicate instrument IDs"):
        ledger.commit(batch, receipt, client, policy, instruments + (instruments[0],), price_book)

    # Stricter turnover limit in Ledger must fail independently even with a valid receipt.
    strict_policy = policy.model_copy(update={"max_turnover_weight": Decimal("0.005")})
    with pytest.raises(LedgerError, match="turnover"):
        ledger.commit(batch, receipt, client, strict_policy, instruments, price_book)

    assert ledger.get_portfolio(client.client_id).version == 0
    assert ledger.transactions == ()
