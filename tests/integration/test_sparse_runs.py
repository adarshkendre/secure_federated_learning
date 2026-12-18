import json
from pathlib import Path

import pytest
import torch

from fededge.aggregation import GlobalModel
from fededge.client import Client
from fededge.config import load_config
from fededge.coordinator import Coordinator
from fededge.data import make_data
from fededge.experiments import run
from fededge.models import flatten

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def server(cfg):
    parts, public = make_data(cfg)
    return Coordinator(cfg, "run", [Client(i, p) for i, p in enumerate(parts)], public)


def test_full_support_matches_dense(cfg):
    policy = load_config(CONFIGS / "sparse.yaml").compression.model_copy(
        update={"k": 39, "clip_radius": 100.0}
    )
    dense = server(cfg)
    full = server(cfg.model_copy(update={"compression": policy}))
    for _ in range(3):
        dense.step(lambda _: None)
        full.step(lambda _: None)
        assert torch.equal(flatten(dense.state.model), flatten(full.state.model))
        assert all(c.residual is None or not c.residual.any() for c in full.clients)


def test_transaction(monkeypatch):
    cfg = load_config(CONFIGS / "noise_simulation.yaml")
    engine = server(cfg)
    seen = []
    original = Client.train

    def observe(self, ctx, model, cfg):
        seen.append(ctx.support)
        return original(self, ctx, model, cfg)

    monkeypatch.setattr(Client, "train", observe)
    dropped = False
    aborted = False
    for _ in range(cfg.rounds):
        seen.clear()
        old = [c.residual for c in engine.clients]
        before = flatten(engine.state.model)
        radius = engine.radius
        charges = len(engine.ledger.releases)
        row = engine.step(lambda _: None)
        assert all(indices == seen[0] for indices in seen)
        changed = {i for i, c in enumerate(engine.clients) if c.residual is not old[i]}
        assert all(c.pending is None for c in engine.clients)
        if row["status"] == "aborted":
            assert not changed and torch.equal(before, flatten(engine.state.model))
            assert radius == engine.radius and len(engine.ledger.releases) == charges
            aborted = True
        else:
            assert len(changed) == row["accepted"]
            dropped |= row["accepted"] < row["invited"]
            assert len(engine.ledger.releases) == charges + 1
            for i in changed:
                residual = engine.clients[i].residual
                assert residual.norm() <= 1.000001 and not residual[list(seen[0])].any()
            omitted = sorted(set(range(39)) - set(seen[0]))
            assert torch.equal(before[omitted], flatten(engine.state.model)[omitted])
    assert dropped and aborted


def test_release_charged_on_apply_failure(tmp_path, monkeypatch):
    cfg = load_config(CONFIGS / "noise_simulation.yaml")

    def fail(*args):
        raise ValueError("apply failed")

    monkeypatch.setattr(GlobalModel, "apply", fail)
    out = tmp_path / "failed"
    with pytest.raises(ValueError, match="apply failed"):
        run(cfg, out)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["released"] == summary["accounting"]["releases"] == 1
    assert summary["aborted"] == summary["applied"] == 0
    assert summary["accounting"]["indicator_rdp_per_order"] == 0.125


def test_budget_stops_before_selection(tmp_path):
    cfg = load_config(CONFIGS / "noise_simulation.yaml")
    for budget, expected in [(1.0, 0), (6.5, 1)]:
        noise = cfg.noise.model_copy(
            update={"illustrative_budget": budget, "adaptive": None}
        )
        summary = run(
            cfg.model_copy(update={"noise": noise, "resources": None}),
            tmp_path / str(expected),
        )
        assert summary["status"] == "illustrative_budget_stop"
        assert summary["accounting"]["releases"] == summary["attempted"] == expected
        assert ("illustrative_epsilon" in summary["accounting"]) == bool(expected)
        assert summary["accounting"]["indicator_rdp_per_order"] == 0


@pytest.mark.parametrize(
    ("name", "payload"), [("sparse", 40), ("noise_simulation", 44)]
)
def test_artifacts(tmp_path, name, payload):
    cfg = load_config(CONFIGS / f"{name}.yaml")
    out = tmp_path / "out"
    summary = run(cfg, out)
    rows = [
        json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()
    ]
    assert summary["privacy"] == "not_provided"
    assert summary["upload_payload_bytes"] == payload
    assert summary["modeled"]["uplink_bytes"] == payload * (
        summary["invited"] - summary["early_dropouts"]
    )
    assert summary["modeled"]["downlink_bytes"] == 156 * summary["invited"]
    for record in [summary, *rows]:
        assert (
            not {
                "residual",
                "noise",
                "bit",
                "members",
                "client_id",
                "delta",
                "epsilon",
                "support",
            }
            & record.keys()
        )
        if cfg.noise:
            assert (
                record["simulation_only"]
                and record["accounting"]["status"] == "illustrative_only"
            )
        else:
            assert "accounting" not in record
    if cfg.noise:
        assert summary["accounting"]["releases"] == summary["released"]
