"""Paired changes from a frozen base configuration, with seed-level statistics."""

import csv
from pathlib import Path
from statistics import mean, stdev
from typing import Annotated, Literal

import yaml
from pydantic import Field, PositiveInt

from . import fashion, vision
from .config import ExperimentConfig, Probability, Settings, UniqueLoader, load_config
from .experiments import run, write_json


class Arm(Settings):
    fraction: float | None = Field(default=None, gt=0, le=1)
    gamma: Probability | None = None
    policy: Literal["fair", "uniform", "cost"] | None = None
    min_uploads: PositiveInt | None = None
    min_recovery: PositiveInt | None = None
    swap_early_recovery: bool = False
    min_hidden: PositiveInt | None = None
    fixed_clip: bool = False


class Ablation(Settings):
    base: str
    seeds: list[int] = Field(min_length=2)
    arms: dict[Annotated[str, Field(pattern="^[a-z][a-z0-9-]{0,39}$")], Arm]


def variant(base: ExperimentConfig, arm: Arm, seed: int) -> ExperimentConfig:
    if not base.resources or not base.compression:
        raise ValueError("Require compression and resource settings")
    data = base.model_dump()
    data["seed"] = seed
    comp, r = data["compression"], data["resources"]
    if arm.fraction is not None:
        comp["k"] = max(1, round(base.dimension * arm.fraction))
    if arm.gamma is not None:
        comp["gamma"] = arm.gamma
    for field in ("policy", "min_uploads", "min_recovery"):
        value = getattr(arm, field)
        if value is not None:
            r[field] = value
    if arm.swap_early_recovery:
        for name in ("low", "medium", "high"):
            d = r[name]
            d["early_dropout"], d["recovery_dropout"] = (
                d["recovery_dropout"],
                d["early_dropout"],
            )
    if arm.min_hidden or arm.fixed_clip:
        if not base.noise:
            raise ValueError("This variant needs Gaussian simulation")
        if arm.min_hidden:
            data["noise"]["min_hidden"] = arm.min_hidden
        if arm.fixed_clip:
            data["noise"]["adaptive"] = None
    return ExperimentConfig.model_validate(data)


def metrics(summary: dict) -> dict:
    costs = summary.get("modeled", {})
    return dict(
        test_accuracy=summary.get("test", {}).get("accuracy"),
        validation_accuracy=summary.get("accuracy"),
        test_loss=summary.get("test", {}).get("loss"),
        applied=summary["applied"],
        aborted=summary["aborted"],
        coverage=summary.get("inclusion_coverage"),
        target_reached=summary.get("target_reached"),
        uplink_bytes=costs.get("uplink_bytes"),
        latency_s=costs.get("latency_s"),
        energy_j=costs.get("energy_j"),
    )


def summarize(records: dict[str, dict[int, dict]]) -> list[dict]:
    reference = records["reference"]
    rows = []
    for name, arm in records.items():
        if arm.keys() != reference.keys():
            raise ValueError("Incomplete seed pairing")
        for metric in next(iter(reference.values())):
            values = [
                float(item[metric]) for item in arm.values() if item[metric] is not None
            ]
            differences = [
                float(item[metric]) - float(reference[seed][metric])
                for seed, item in arm.items()
                if item[metric] is not None and reference[seed][metric] is not None
            ]
            rows.append(
                dict(
                    arm=name,
                    metric=metric,
                    n=len(values),
                    mean=mean(values) if values else None,
                    sd=stdev(values) if len(values) > 1 else None,
                    pairs=len(differences),
                    paired_mean=mean(differences) if differences else None,
                    paired_sd=stdev(differences) if len(differences) > 1 else None,
                )
            )
    return rows


def ablate(path: Path, output: Path, download: bool = False) -> dict:
    spec = Ablation.model_validate(
        yaml.load(path.read_text(encoding="utf8"), Loader=UniqueLoader)
    )
    if (
        len(spec.arms) < 2
        or len(set(spec.seeds)) != len(spec.seeds)
        or spec.arms.get("reference") != Arm()
    ):
        raise ValueError("Use unique seeds and an unchanged reference arm")
    base = load_config(path.parent / spec.base)
    jobs = [
        (name, variant(base, arm, seed))
        for seed in spec.seeds
        for name, arm in spec.arms.items()
    ]
    if len({cfg.model_dump_json() for _, cfg in jobs}) != len(jobs):
        raise ValueError("Each arm must produce a distinct configuration")
    if output.exists():
        raise ValueError("Output already exists")
    if base.dataset == "fashion_mnist":
        fashion.prepare(download)
    elif base.dataset in vision.SOURCES:
        vision.prepare(base.dataset, download)
    elif download:
        raise ValueError("Synthetic experiments do not support --download")
    output.mkdir(parents=True)
    records = {name: {} for name in spec.arms}
    for i, (name, cfg) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {name}", flush=True)
        records[name][cfg.seed] = metrics(run(cfg, output / f"{i:03d}-{name}"))
    rows = summarize(records)
    with (output / "ablation.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "ablation.json", dict(statistics=rows, study=spec.model_dump()))
    return dict(runs=len(jobs), arms=len(spec.arms), output=str(output))
