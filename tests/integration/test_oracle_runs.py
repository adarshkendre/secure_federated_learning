import json
import sys
from pathlib import Path

import pytest
import torch

from fededge import cli
from fededge.client import Client
from fededge.config import ExperimentConfig, load_config
from fededge.coordinator import Coordinator
from fededge.data import make_data
from fededge.experiments import run
from fededge.models import flatten

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.mark.parametrize("failure", ["apply", "acknowledge"])
def test_reconcile_once(failure, monkeypatch):
    cfg = load_config(CONFIGS / "oracle.yaml")
    shards, public = make_data(cfg)
    server = Coordinator(
        cfg, "run", [Client(i, d) for i, d in enumerate(shards)], public
    )
    before = flatten(server.state.model)
    rows = []

    def fail(*args):
        raise RuntimeError("interruption")

    with monkeypatch.context() as m:
        m.setattr(server.state if failure == "apply" else server.oracle, failure, fail)
        with pytest.raises(RuntimeError, match="interruption"):
            server.step(rows.append)
    assert rows[0]["status"] == ("released" if failure == "apply" else "applied")
    ctx = server.oracle.pending
    receipt = server.oracle.recover(ctx)
    expected = before.clone()
    expected[list(ctx.support)] += receipt.mean[:-1]
    assert {
        c.client_id for c in server.clients if c.residual is not None
    } == receipt.included
    with pytest.raises(RuntimeError, match="Reconcile"):
        server.step(rows.append)
    assert server.reconcile()
    assert not server.reconcile()
    assert torch.equal(flatten(server.state.model), expected)
    assert server.state.version == server.oracle.version == 1
    assert len(server.ledger.releases) == 1 and server.attempts == 1


@pytest.mark.parametrize("name", ["oracle", "fixed_point"])
def test_simulation_outputs(name, tmp_path):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    out = tmp_path / "run"
    summary = run(cfg, out)
    rows = [
        json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()
    ]
    assert summary["aborts_by_phase"] == {"upload": 4, "recovery": 1}
    assert summary["applied"] == summary["released"] == 5
    for row in rows:
        assert row["simulation_only"] and row["aggregation"] == "simulated"
        if row["status"] == "aborted":
            assert row["version_before"] == row["version_after"]
            assert "release_id" not in row
    manifest = json.loads((out / "manifest.json").read_text())
    for item in (summary, manifest):
        assert item["simulation_only"] and not item["cryptographic_confidentiality"]
        assert item["privacy"] == "not_provided"
    if cfg.fixed_point:
        assert summary["signed_headroom"] == 17767
        assert summary["modeled"]["uplink_bytes"] == 1140
        assert all("accounting" not in row for row in [summary, *rows])
        assert "epsilon" not in (out / "summary.json").read_text()
    else:
        assert summary["accounting"]["releases"] == 5


def test_float_matches_plain(tmp_path):
    cfg = load_config(CONFIGS / "sparse.yaml")
    baseline = run(cfg, tmp_path / "plain")
    oracle = run(
        cfg.model_copy(update={"aggregation": "simulated"}), tmp_path / "oracle"
    )
    for key in ("loss", "accuracy", "aborted", "applied", "modeled"):
        assert baseline[key] == oracle[key]


def test_unsafe_settings():
    cfg = load_config(CONFIGS / "fixed_point.yaml")
    for change in (
        {"aggregation": "plain"},
        {"compression": None},
        {"fixed_point": {"scale": 10000, "modulus": 30000}},
        {"fixed_point": {"scale": 1, "modulus": 2**32 + 1}},
    ):
        with pytest.raises(ValueError):
            ExperimentConfig.model_validate(cfg.model_dump() | change)
    noisy = load_config(CONFIGS / "oracle.yaml")
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(
            noisy.model_dump() | {"fixed_point": cfg.fixed_point}
        )


def test_secure_cli_fails_closed(tmp_path, monkeypatch):
    source = (CONFIGS / "oracle.yaml").read_text()
    path = tmp_path / "secure.yaml"
    path.write_text(source.replace("aggregation: simulated", "aggregation: secure"))
    out = tmp_path / "rejected"
    monkeypatch.setattr(
        sys, "argv", ["fededge", "run", "--config", str(path), "--output", str(out)]
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2 and not out.exists()
