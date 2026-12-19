"""Read aggregate run artifacts through a narrow display and export schema."""

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

COUNTS = "attempted applied released aborted elapsed_s accuracy loss inclusion_coverage coordinate_coverage".split()
COSTS = "energy_j latency_s downlink_bytes uplink_bytes control_down_bytes control_up_bytes".split()
ROUND = "attempt version_after elapsed_s accuracy loss accepted invited recovery_responders early_dropouts upload_dropouts recovery_dropouts fraction coordinate_coverage clip_radius next_clip_radius".split()
SETTINGS = "clients cohort_size train_size public_size rounds learning_rate local_epochs batch_size alpha target_accuracy".split()


@dataclass
class DisplayRun:
    overview: dict
    settings: dict
    rounds: list[dict]
    participation: list[dict]


def numbers(source: dict, keys: list[str]) -> dict:
    values = {}
    for key in keys:
        value = source.get(key)
        if value is not None:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid aggregate field")
            values[key] = value
    return values


def choice(value: str, allowed: str) -> str:
    if value not in allowed.split():
        raise ValueError("Unknown artifact category")
    return value


def read_run(folder: Path) -> DisplayRun:
    files = [folder / n for n in ("manifest.json", "summary.json", "rounds.jsonl")]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("Incomplete artifact set")
    m, s = [json.loads(path.read_text(encoding="utf8")) for path in files[:2]]
    if m["run_id"] != s["run_id"] or m["aggregation"] != s["aggregation"]:
        raise ValueError("Mismatched run")
    c = m["config"]
    overview = dict(
        dataset=choice(c["dataset"], "fashion_mnist synthetic femnist cifar10"),
        model=choice(c["model"], "cnn linear rgb_cnn"),
        partition=choice(c["partition"], "iid dirichlet writer"),
        scheduler=choice(
            m["selection"], "uniform_without_replacement fair uniform cost"
        ),
        weighting=choice(s["weighting"], "uniform sample_weighted_fedavg"),
        backend=choice(s["aggregation"], "plain simulated"),
        encoding=choice(s.get("encoding", "float32"), "float32 fixed_point"),
        status=choice(
            s["status"], "completed failed all_aborted illustrative_budget_stop"
        ),
        **numbers(s, COUNTS),
        **numbers(s.get("modeled", {}), COSTS),
    )
    if "test" in s:
        overview.update(
            {
                "test_" + key: value
                for key, value in numbers(s["test"], ["accuracy", "loss"]).items()
            }
        )
    if (
        not {"attempted", "applied", "released", "aborted", "elapsed_s"}
        <= overview.keys()
    ):
        raise ValueError("Missing aggregate totals")
    settings = numbers(c, SETTINGS)
    settings.update(
        numbers(
            c.get("compression") or {}, ["k", "gamma", "clip_radius", "residual_bound"]
        )
    )
    settings.update(
        numbers(c.get("resources") or {}, ["min_uploads", "min_recovery", "deadline_s"])
    )
    settings.update(
        numbers(c.get("noise") or {}, ["min_hidden", "max_colluding", "sum_std"])
    )
    settings.update(
        numbers(s, ["dimension", "upload_payload_bytes", "signed_headroom"])
    )
    settings.update(
        {
            "target_" + k: v
            for k, v in numbers(
                s.get("first_target", {}),
                ["attempt", "elapsed_s", "modeled_energy_j", "modeled_bytes"],
            ).items()
        }
    )
    participation = []
    for label in ("low", "medium", "high"):
        group = s.get("by_class", {}).get(label)
        if group:
            participation.append(
                dict(
                    device=label,
                    **numbers(
                        group,
                        ["selected", "included", "selection_rate", "inclusion_rate"],
                    ),
                )
            )
    rows = []
    elapsed = 0.0
    for line in files[2].read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if (
            r["round_id"] != f"{s['run_id']}/{len(rows) + 1}"
            or r["attempt"] != len(rows) + 1
        ):
            raise ValueError("Inconsistent attempt sequence")
        elapsed += r["elapsed_s"]
        row = dict(
            status=choice(r["status"], "aborted released applied"),
            phase=choice(
                r.get("failure_phase", "none"),
                "none admission training upload recovery hidden_shares aggregation apply acknowledgement evaluation",
            ),
            cumulative_s=elapsed,
            **numbers(r, ROUND),
            **numbers(r.get("modeled", {}), COSTS),
        )
        if ("accuracy" in row) != ("loss" in row):
            raise ValueError("Incomplete evaluation")
        if "energy_j" in row and (
            not set(COSTS) <= row.keys()
            or not set(COSTS) <= overview.keys()
            or "inclusion_coverage" not in overview
            or not {
                "invited",
                "accepted",
                "recovery_responders",
                "early_dropouts",
                "upload_dropouts",
                "recovery_dropouts",
            }
            <= row.keys()
        ):
            raise ValueError("Incomplete resource metrics")
        if (
            "coordinate_coverage" in row
            and not {"fraction", "clip_radius"} <= row.keys()
        ):
            raise ValueError("Incomplete compression metrics")
        a = r.get("accounting", {})
        if (
            c.get("privacy") == "gaussian_simulation"
            and a.get("scope") == "ideal_aggregate_only"
            and a.get("status") == "illustrative_only"
        ):
            row.update(numbers(a, ["illustrative_epsilon", "delta"]))
        rows.append(row)
    if (
        len(rows) != s["attempted"]
        or sum(r["status"] == "applied" for r in rows) != s["applied"]
    ):
        raise ValueError("Inconsistent run counts")
    return DisplayRun(overview, settings, rows, participation)


def discover(root: Path) -> tuple[dict[str, DisplayRun], int]:
    runs = {}
    skipped = 0
    for path in sorted(root.rglob("manifest.json")):
        folder = path.parent
        name = folder.relative_to(root).as_posix()
        if not re.fullmatch(
            r"[a-zA-Z0-9_][a-zA-Z0-9_./-]*", name
        ) or not folder.resolve().is_relative_to(root.resolve()):
            skipped += 1
            continue
        try:
            runs[name] = read_run(folder)
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ):
            skipped += 1
    return runs, skipped


def read_statistics(path: Path) -> list[dict]:
    """Allow only known metrics, safe arm names and finite aggregate values."""
    if path.is_symlink() or path.stat().st_size > 1_000_000:
        raise ValueError("Invalid statistics file")
    metrics = "test_accuracy validation_accuracy test_loss applied aborted coverage target_reached uplink_bytes latency_s energy_j"
    rows = []
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not re.fullmatch("[a-z][a-z0-9-]{0,39}", row["arm"]):
                raise ValueError("Invalid arm")
            fields = ["mean", "sd", "paired_mean", "paired_sd"]
            values = numbers({k: float(row[k]) for k in fields if row[k]}, fields)
            n, pairs = int(row["n"]), int(row["pairs"])
            if not 0 <= pairs <= n or any(
                (key in values) != (count >= minimum)
                for key, count, minimum in [
                    ("mean", n, 1),
                    ("sd", n, 2),
                    ("paired_mean", pairs, 1),
                    ("paired_sd", pairs, 2),
                ]
            ):
                raise ValueError("Inconsistent statistics")
            if n:
                rows.append(
                    dict(
                        arm=row["arm"],
                        metric=choice(row["metric"], metrics),
                        n=n,
                        pairs=pairs,
                        **values,
                    )
                )
    return rows
