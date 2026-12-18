import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from .client import Client
from .config import ExperimentConfig
from .coordinator import Coordinator
from .data import make_data
from .metrics import add_attempt
from .models import schema
from .privacy import BudgetStop


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(cfg: ExperimentConfig, output: Path) -> dict:
    cfg = ExperimentConfig.model_validate(cfg.model_dump())
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(
            f"Output already exists: {output}. Choose a new directory."
        ) from exc
    start = perf_counter()
    run_id = uuid4().hex
    shards, public = make_data(cfg)
    clients = [Client(i, part) for i, part in enumerate(shards)]
    server = Coordinator(cfg, run_id, clients, public)
    common = dict(
        artifact_version=3 if cfg.compression else 2 if cfg.resources else 1,
        run_id=run_id,
        aggregation=cfg.aggregation,
        privacy="not_provided",
        weighting=cfg.weighting,
        mode="cpu_simulation",
        energy="modeled" if cfg.resources else "unavailable",
        network="modeled" if cfg.resources else "unavailable",
    )
    if cfg.compression:
        common.update(
            simulation_only=True,
            noise_mode=cfg.privacy,
            coordinates=cfg.compression.k,
            dimension=cfg.classes * (cfg.features + 1),
            upload_payload_bytes=cfg.upload_size * 4,
        )
    write_json(
        output / "manifest.json",
        dict(
            **common,
            config=cfg.model_dump(),
            model_schema=schema(server.state.model),
            split="synthetic-v1: shuffled train / public holdout",
            denominator=cfg.cohort_size
            if cfg.weighting == "uniform"
            else "selected_sample_total",
            selection=cfg.resources.policy
            if cfg.resources
            else "uniform_without_replacement",
            python=platform.python_version(),
            system=platform.system(),
            machine=platform.machine(),
            torch_threads=torch.get_num_threads(),
            packages={
                p: version(p)
                for p in ("fededge-pr", "torch", "numpy", "pydantic", "PyYAML")
            },
        ),
    )
    summary = dict(
        **common, status="failed", attempted=0, released=0, aborted=0, applied=0
    )
    with (output / "rounds.jsonl").open("x", encoding="utf-8") as stream:

        def record(row: dict) -> None:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            summary["attempted"] += 1
            summary["released"] += int(row["status"] != "aborted")
            summary["aborted"] += int(row["status"] == "aborted")
            summary["applied"] += int(row["status"] == "applied")
            if server.scheduler:
                add_attempt(summary, row)
                summary["inclusion_coverage"] = (
                    len(server.scheduler.included) / cfg.clients
                )
            if "accuracy" in row:
                summary.update(
                    accuracy=row["accuracy"],
                    loss=row["loss"],
                    evaluated_version=row["version_after"],
                )
            if cfg.compression:
                summary["coordinate_coverage"] = row["coordinate_coverage"]

        try:
            for _ in range(cfg.rounds):
                server.step(record)
            summary["status"] = "completed" if summary["applied"] else "all_aborted"
        except BudgetStop:
            summary["status"] = "illustrative_budget_stop"
        finally:
            if server.ledger:
                summary["accounting"] = server.ledger.report()
            summary.update(
                elapsed_s=perf_counter() - start, model_version=server.state.version
            )
            write_json(output / "summary.json", summary)
    return summary
