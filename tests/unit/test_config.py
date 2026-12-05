from src.config import build_default_policy


def test_policy_is_derived_from_client_risk_profile(client):
    policy = build_default_policy(client)
    assert policy.client_id == client.client_id
    assert policy.max_instrument_risk_tier == 4
    assert policy.band_for(next(iter(policy.asset_class_bands)).asset_class) is not None
