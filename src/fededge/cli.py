import argparse
import json
from pathlib import Path

import torch
import yaml

from .config import load_config
from .experiments import run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FedEdge-PR offline, nonprivate CPU simulator"
    )
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("run", help="Train a synthetic dense or sparse model")
    command.add_argument(
        "--config", required=True, type=Path, help="Experiment YAML file"
    )
    command.add_argument("--output", required=True, type=Path, help="New run directory")
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        torch.set_num_threads(1)
        print(json.dumps(run(cfg, args.output), indent=2))
    except (OSError, ValueError, RuntimeError, OverflowError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
