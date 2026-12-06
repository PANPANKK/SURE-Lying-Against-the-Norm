from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    required = {"seed", "data", "model", "training", "experts", "inference"}
    missing = required.difference(config)
    if missing:
        raise ValueError(f"Missing configuration sections: {sorted(missing)}")

    experts = config["experts"]
    if len(experts) != 4:
        raise ValueError("SURE expects exactly four experts.")
    names = [expert["name"] for expert in experts]
    if len(set(names)) != len(names):
        raise ValueError("Expert names must be unique.")
    for expert in experts:
        ratio = float(expert["sparse_ratio"])
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"Invalid sparse ratio for {expert['name']}: {ratio}")

    stages = config["inference"]["stages"]
    if stages != [[0], [0, 1], [0, 1, 2, 3]]:
        raise ValueError("The released cascade must follow 1 -> 2 -> 4 activation.")
    rates = config["inference"]["continuation_rates"]
    if len(rates) != 2 or any(not 0.0 <= float(rate) <= 1.0 for rate in rates):
        raise ValueError("Two continuation rates in [0, 1] are required.")

