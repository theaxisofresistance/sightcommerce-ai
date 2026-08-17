from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass
class DomainConfig:
    key: str
    name: str
    entity_name: str
    zone_name: str
    dwell_seconds: float
    deep_dwell_seconds: float
    metrics: dict
    recommendations: dict

DOMAIN_KEYS = {
    "Supermarket / Grocery": "grocery",
    "Fashion / Clothing": "fashion",
    "Electronics": "electronics",
    "Automotive Showroom": "automotive",
}

def load_domain(key: str, config_dir: str | Path = "configs") -> DomainConfig:
    path = Path(config_dir) / f"{key}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DomainConfig(
        key=key,
        name=raw["name"],
        entity_name=raw["entity_name"],
        zone_name=raw["zone_name"],
        dwell_seconds=float(raw["dwell_seconds"]),
        deep_dwell_seconds=float(raw["deep_dwell_seconds"]),
        metrics=raw.get("metrics", {}),
        recommendations=raw.get("recommendations", {}),
    )
