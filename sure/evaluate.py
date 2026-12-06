from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import validate_config
from .engine import evaluate_cascade
from .metrics import classification_metrics_from_predictions
from .pipeline import load_run, make_loader, prepare_data
from .cascade import AdaptiveCascade


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained SURE run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--manifest", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    with (run_dir / "resolved_config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    validate_config(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = prepare_data(config, args.manifest)
    loader = make_loader(datasets["test"], config, False, int(config["seed"]))
    models, calibration = load_run(config, run_dir, device)
    cascade = AdaptiveCascade(models, calibration).to(device)
    labels, scores, active, _ = evaluate_cascade(cascade, loader, device)
    predictions = calibration.predict_labels(scores, active)
    metrics = classification_metrics_from_predictions(
        labels,
        scores,
        predictions,
        calibration.stage_thresholds
        if calibration.stage_thresholds is not None
        else calibration.decision_threshold,
    )
    metrics["average_active_experts"] = float(active.mean())
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

