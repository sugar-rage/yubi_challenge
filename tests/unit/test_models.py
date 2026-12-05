from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.models import ClientProfile, Holding, PortfolioState, RiskProfile


def test_frozen_client_profile(client):
    with pytest.raises(ValidationError):
        client.client_id = "CHANGED"


def test_negative_holding_rejected():
    with pytest.raises(ValidationError):
        Holding(instrument_id="EQ", quantity=Decimal("-1"))


def test_non_finite_cash_rejected(client):
    with pytest.raises(ValidationError):
        PortfolioState(client_id=client.client_id, version=0, cash="NaN", holdings=())


def test_duplicate_holding_rejected(client):
    with pytest.raises(ValidationError):
        PortfolioState(
            client_id=client.client_id, version=0, cash="1",
            holdings=(Holding(instrument_id="EQ", quantity="1"), Holding(instrument_id="EQ", quantity="2")),
        )


def test_risk_profile_enum_validation():
    with pytest.raises(ValidationError):
        ClientProfile(client_id="x", risk_profile="reckless", investment_horizon_years=5,
                      initial_capital="100", investment_goal="Growth")
