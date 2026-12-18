import json
from pathlib import Path

import pytest
import torch

from fededge.client import Client
from fededge.config import load_config
from fededge.coordinator import Coordinator
from fededge.data import make_data
from fededge.experiments import run
from fededge.models import flatten

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def scenario(**changes):
    cfg = load_config(CONFIGS / "resource_aware.yaml")
    r = cfg.resources
    d = r.high.model_copy(
        update=dict(
            availability=1.0,
            early_dropout=0.0,
            upload_dropout=0.0,
            recovery_dropout=0.0,
        )
        | changes
    )
    r = r.model_copy(update=dict(low=d, medium=d, high=d))
    return cfg.model_copy(update=dict(resources=r, rounds=2))


@pytest.mark.parametrize(
    ("change", "phase", "trained", "accepted"),
    [
        ({"availability": 0.0}, "admission", 0, 0),
        ({"early_dropout": 1.0}, "upload", 0, 0),
        ({"upload_dropout": 1.0}, "upload", 6, 0),
        ({"recovery_dropout": 1.0}, "recovery", 6, 6),
    ],
)
def test_abort_preserves_weights(change, phase, trained, accepted):
    cfg = scenario(**change)
    shards, public = make_data(cfg)
    server = Coordinator(
        cfg, "test", [Client(i, data) for i, data in enumerate(shards)], public
    )
    before = flatten(server.state.model)
    rows = []
    server.step(rows.append)
    row = rows[0]
    assert row["failure_phase"] == phase and row["status"] == "aborted"
    assert "release_id" not in row and row["accepted"] == accepted
    assert row["modeled"]["uplink_bytes"] == trained * 156
    assert row["modeled"]["downlink_bytes"] == row["invited"] * 156
    assert (row["modeled"]["energy_j"] > 0) == (phase != "admission")
    assert (
        torch.equal(before, flatten(server.state.model)) and server.state.version == 0
    )


def test_all_aborted(tmp_path):
    summary = run(scenario(availability=0.0), tmp_path / "none")
    assert summary["status"] == "all_aborted" and summary["aborted"] == 2
    assert summary["upload_loss_rate"] is None and "accuracy" not in summary
    assert summary["modeled"]["energy_j"] == 0


def test_depletion_and_last_evaluation(tmp_path):
    cfg = scenario(energy_j=3.0)
    cfg = cfg.model_copy(update={"clients": 6})
    summary = run(cfg, tmp_path / "battery")
    assert summary["attempted"] == 2 and summary["applied"] == 1
    assert summary["aborts_by_phase"] == {"admission": 1}
    assert summary["evaluated_version"] == 1 and "accuracy" in summary


@pytest.mark.parametrize("name", ["resource_aware", "uniform_eligible"])
def test_paired_runs(name, tmp_path):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    histories = []
    for directory in ("a", "b"):
        path = tmp_path / directory
        summary = run(cfg, path)
        rows = [
            json.loads(line)
            for line in (path / "rounds.jsonl").read_text().splitlines()
        ]
        assert summary["attempted"] == len(rows) == cfg.rounds
        assert 0 < summary["aborted"] < cfg.rounds
        assert summary["applied"] + summary["aborted"] == cfg.rounds
        assert summary["network"] == summary["energy"] == "modeled"
        assert sum(g["included"] for g in summary["by_class"].values()) == sum(
            r["accepted"] for r in rows if r["status"] == "applied"
        )
        for k in (
            "energy_j",
            "latency_s",
            "downlink_bytes",
            "uplink_bytes",
            "control_up_bytes",
            "control_down_bytes",
        ):
            assert summary["modeled"][k] == pytest.approx(
                sum(r["modeled"][k] for r in rows)
            )
        for row in rows:
            assert row["recovery_responders"] <= row["accepted"] <= row["invited"]
            assert row["version_after"] - row["version_before"] == int(
                row["status"] == "applied"
            )
            assert row["modeled"]["latency_s"] <= cfg.resources.deadline_s
            assert (
                not {"members", "client_id", "remaining", "responders", "trace"}
                & row.keys()
            )
            for field in ("elapsed_s", "round_id", "release_id"):
                row.pop(field, None)
        histories.append(rows)
    assert histories[0] == histories[1]
