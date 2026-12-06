from __future__ import annotations

import argparse
import json

from .config import load_config
from .pipeline import train_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate SURE.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_pipeline(
        config=load_config(args.config),
        manifest_path=args.manifest,
        output_dir=args.output,
    )
    print(json.dumps(summary["test_metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

