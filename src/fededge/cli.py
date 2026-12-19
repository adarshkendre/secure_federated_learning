import argparse
import json
from pathlib import Path

import torch
import yaml

from . import vision
from .ablation import ablate
from .benchmark import compare
from .config import load_config
from .experiments import run
from .fashion import prepare


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FedEdge-PR offline, nonprivate CPU simulator"
    )
    commands = parser.add_subparsers(required=True, dest="action")
    for name, help_text in (
        ("run", "Train a dense or sparse model"),
        ("compare", "Run paired Fashion-MNIST benchmarks"),
        ("ablate", "Run a paired multi-seed study"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "--config", required=True, type=Path, help="Experiment YAML file"
        )
        command.add_argument(
            "--output", required=True, type=Path, help="New run directory"
        )
        command.add_argument(
            "--download",
            action="store_true",
            help="Allow explicit image dataset download",
        )
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        if args.action == "ablate":
            print(json.dumps(ablate(args.config, args.output, args.download), indent=2))
            return
        if args.action == "compare":
            print(
                json.dumps(compare(args.config, args.output, args.download), indent=2)
            )
            return
        cfg = load_config(args.config)
        if cfg.dataset == "fashion_mnist":
            prepare(args.download)
        elif cfg.dataset in vision.SOURCES:
            vision.prepare(cfg.dataset, args.download)
        elif args.download:
            parser.error("Synthetic experiments do not support --download")
        print(json.dumps(run(cfg, args.output), indent=2))
    except (OSError, ValueError, RuntimeError, OverflowError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
