"""Matched paired experiments and aggregate statistics."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

import yaml
from pydantic import Field

from .config import ExperimentConfig, Settings, UniqueLoader, load_config
from .experiments import run, write_json
from .fashion import prepare


class Study(Settings):
    base: str
    seeds: list[int] = Field(min_length=1)
    alphas: list[float]
    policies: list[Literal["uniform", "cost", "fair"]] = Field(min_length=1)


def cases(base: ExperimentConfig, study: Study) -> list[tuple[str, ExperimentConfig]]:
    if (
        base.dataset != "fashion_mnist"
        or not base.resources
        or not base.compression
        or base.compression.k >= base.dimension
        or base.noise
        or base.fixed_point
    ):
        raise ValueError(
            "Comparison requires a noise-free Fashion-MNIST resource config with compression"
        )
    for options in (study.seeds, study.alphas, study.policies):
        if len(set(options)) != len(options):
            raise ValueError("Duplicate benchmark option")
    result = []
    for seed in study.seeds:
        for alpha in [None, *study.alphas]:
            for policy in study.policies:
                for label, k in [
                    ("dense", base.dimension),
                    ("sparse", base.compression.k),
                ]:
                    data = base.model_dump()
                    data.update(
                        seed=seed,
                        partition="iid" if alpha is None else "dirichlet",
                        alpha=alpha,
                    )
                    data["resources"]["policy"] = policy
                    data["compression"]["k"] = k
                    key = f"{'iid' if alpha is None else f'alpha-{alpha}'}-{policy}-{label}"
                    result.append((key, ExperimentConfig.model_validate(data)))
    return result


def compare(config: Path, output: Path, download: bool = False) -> dict:
    study = Study.model_validate(
        yaml.load(config.read_text(encoding="utf8"), Loader=UniqueLoader)
    )
    jobs = cases(load_config(config.parent / study.base), study)
    if output.exists():
        raise ValueError("Output already exists. Choose a new directory.")
    prepare(download)
    output.mkdir(parents=True)
    groups = defaultdict(list)
    for i, (key, cfg) in enumerate(jobs, 1):
        name = f"{i:03d}-{key}"
        print(f"[{i}/{len(jobs)}] {key}", flush=True)
        s = run(cfg, output / name)
        cost = s.get("modeled", {})
        groups[key].append(
            dict(
                run=name,
                applied=s["applied"],
                aborted=s["aborted"],
                test_accuracy=s.get("test", {}).get("accuracy"),
                validation_accuracy=s.get("accuracy"),
                uplink_bytes=cost.get("uplink_bytes"),
                energy_j=cost.get("energy_j"),
                latency_s=cost.get("latency_s"),
                coverage=s.get("inclusion_coverage"),
                reached=s.get("target_reached"),
            )
        )
    rows = []
    for key, records in groups.items():
        row = dict(method=key, runs=len(records))
        for metric in records[0]:
            if metric == "run":
                continue
            values = [float(r[metric]) for r in records if r[metric] is not None]
            row[metric + "_n"] = len(values)
            row[metric + "_mean"] = mean(values) if values else None
            row[metric + "_sd"] = stdev(values) if len(values) > 1 else None
        rows.append(row)
    with (output / "comparison.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "comparison.json", {"groups": rows, "runs": groups})
    return {"runs": len(jobs), "methods": len(rows), "output": str(output)}
