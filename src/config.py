from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

from src.models.client import ClientProfile, RiskProfile
from src.models.instrument import AssetClass
from src.models.policy import AssetClassBand, PolicyConstraints

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "default_policy.yaml"


def load_policy_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError("Policy configuration must be a YAML mapping")
    return data


def build_default_policy(
    client: ClientProfile,
    policy_version: str = "v1",
    effective_date: date | None = None,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> PolicyConstraints:
    """Derive a client policy; instrument risk tolerance follows the risk profile."""
    config = load_policy_config(config_path)
    profile_key = client.risk_profile.value
    try:
        profile_config = config["risk_profiles"][profile_key]
    except KeyError as exc:
        raise ValueError(f"No policy defaults for risk profile: {profile_key}") from exc

    bands = tuple(
        AssetClassBand(
            asset_class=AssetClass(item["asset_class"]),
            minimum_weight=item["minimum_weight"],
            maximum_weight=item["maximum_weight"],
        )
        for item in config["asset_class_bands"]
    )
    return PolicyConstraints(
        client_id=client.client_id,
        policy_version=policy_version,
        effective_date=effective_date or date.today(),
        max_instrument_risk_tier=int(profile_config["max_instrument_risk_tier"]),
        max_single_instrument_weight=config["max_single_instrument_weight"],
        min_cash_weight=config["min_cash_weight"],
        min_liquid_weight=config["min_liquid_weight"],
        max_turnover_weight=config["max_turnover_weight"],
        minimum_trade_notional=config["minimum_trade_notional"],
        restricted_instrument_ids=client.restricted_instrument_ids,
        restricted_asset_classes=client.restricted_asset_classes,
        asset_class_bands=bands,
    )
