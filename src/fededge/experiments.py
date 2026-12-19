import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from . import vision
from .client import Client
from .config import ExperimentConfig
from .coordinator import Coordinator
from .data import make_data, test_data
from .fashion import FILES
from .metrics import add_attempt
from .models import evaluate, schema
from .privacy import BudgetStop


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(cfg: ExperimentConfig, output: Path) -> dict:
    cfg = ExperimentConfig.model_validate(cfg.model_dump())
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new directory.")
    start = perf_counter()
    shards, public = make_data(cfg)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(
            f"Output already exists: {output}. Choose a new directory."
        ) from exc
    run_id = uuid4().hex
    clients = [Client(i, part) for i, part in enumerate(shards)]
    server = Coordinator(cfg, run_id, clients, public)
    common = dict(
        artifact_version=4
        if server.oracle
        else 3
        if cfg.compression
        else 2
        if cfg.resources
        else 1,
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
            dimension=cfg.dimension,
            upload_payload_bytes=cfg.upload_bytes,
        )
    if server.oracle:
        common.update(
            simulation_only=True,
            cryptographic_confidentiality=False,
            encoding="fixed_point" if cfg.fixed_point else "float32",
            upload_payload_bytes=cfg.upload_bytes,
        )
    if cfg.fixed_point and cfg.compression:
        common.update(
            signed_headroom=cfg.fixed_point.headroom(
                cfg.cohort_size, cfg.compression.clip_radius
            ),
            rounding_bound_per_coordinate=0.5 / cfg.fixed_point.scale,
            accounting_status="unavailable",
        )
    if cfg.dataset == "fashion_mnist":
        common.update(artifact_version=5, dimension=cfg.dimension)
    if cfg.dataset in vision.SOURCES:
        common.update(artifact_version=6, dimension=cfg.dimension)
    provenance = {}
    if cfg.dataset in vision.SOURCES:
        repo, revision, _ = vision.SOURCES[cfg.dataset]
        provenance = dict(
            dataset_repo=repo,
            dataset_revision=revision,
            source_sha256=vision.HASHES[cfg.dataset],
            test_size=cfg.public_size if cfg.dataset == "femnist" else 10000,
        )
    write_json(
        output / "manifest.json",
        dict(
            **common,
            config=cfg.model_dump(),
            model_schema=schema(server.state.model),
            **provenance,
            split={
                "fashion_mnist": "Fashion-MNIST train / validation from train, final t10k",
                "cifar10": "CIFAR-10 train / validation from train, official test",
                "femnist": "FEMNIST writer-disjoint train, validation and test from train",
                "synthetic": "synthetic-v1: shuffled train / public holdout",
            }[cfg.dataset],
            source_md5=FILES if cfg.dataset == "fashion_mnist" else None,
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
                if (
                    cfg.target_accuracy is not None
                    and row["accuracy"] >= cfg.target_accuracy
                    and "first_target" not in summary
                ):
                    costs = summary.get("modeled", {})
                    summary["first_target"] = dict(
                        attempt=row["attempt"],
                        elapsed_s=perf_counter() - start,
                        modeled_energy_j=costs.get("energy_j"),
                        modeled_latency_s=costs.get("latency_s"),
                        modeled_bytes=sum(
                            costs.get(k, 0)
                            for k in (
                                "downlink_bytes",
                                "uplink_bytes",
                                "control_up_bytes",
                                "control_down_bytes",
                            )
                        )
                        if costs
                        else None,
                    )
            if cfg.compression:
                summary["coordinate_coverage"] = row["coordinate_coverage"]

        try:
            try:
                for _ in range(cfg.rounds):
                    server.step(record)
                status = "completed" if summary["applied"] else "all_aborted"
            except BudgetStop:
                status = "illustrative_budget_stop"
            if cfg.dataset != "synthetic" and summary["applied"]:
                summary["test"] = evaluate(server.state.model, test_data(cfg))
            summary["status"] = status
        finally:
            if cfg.target_accuracy is not None:
                summary["target_reached"] = "first_target" in summary
            if server.ledger:
                summary["accounting"] = server.ledger.report()
            summary.update(
                elapsed_s=perf_counter() - start, model_version=server.state.version
            )
            write_json(output / "summary.json", summary)
    return summary
