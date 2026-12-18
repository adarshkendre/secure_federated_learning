import json
import socket
import sys
from pathlib import Path

import pytest

from fededge import cli, coordinator
from fededge.aggregation import GlobalModel
from fededge.client import Client
from fededge.experiments import run
from fededge.models import flatten, initialize


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["smoke", "fedavg"])
def test_cli(name, tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    config = Path(__file__).resolve().parents[2] / "configs" / f"{name}.yaml"
    results = []
    for i in range(2):
        out = tmp_path / str(i)
        monkeypatch.setattr(
            sys,
            "argv",
            ["fededge", "run", "--config", str(config), "--output", str(out)],
        )
        cli.main()
        manifest = read(out / "manifest.json")
        summary = read(out / "summary.json")
        rows = [
            json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()
        ]
        assert manifest["run_id"] == summary["run_id"]
        assert summary["weighting"] == (
            "uniform" if name == "smoke" else "sample_weighted_fedavg"
        )
        assert summary["status"] == "completed"
        assert (
            len(rows)
            == summary["attempted"]
            == summary["released"]
            == summary["applied"]
            == 3
        )
        assert summary["aborted"] == 0
        assert len({r["round_id"] for r in rows}) == 3
        assert [r["version_after"] for r in rows] == [1, 2, 3]
        assert summary["accuracy"] == rows[-1]["accuracy"]
        assert summary["loss"] == rows[-1]["loss"]
        assert all(
            0 <= r["accuracy"] <= 1 and r["loss"] >= 0 and r["elapsed_s"] >= 0
            for r in rows
        )
        for item in [manifest, summary, *rows]:
            assert item["privacy"] == "not_provided" and item["aggregation"] == "plain"
            assert (
                not {
                    "epsilon",
                    "client_id",
                    "delta",
                    "members",
                    "samples",
                    "ids",
                    "x",
                    "y",
                }
                & item.keys()
            )
        results.append([(r["accuracy"], r["loss"]) for r in rows])
    assert results[0] == results[1]
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert read(out / "summary.json") == summary


@pytest.mark.parametrize(
    ("owner", "method", "status", "released", "version"),
    [
        (Client, "train", "aborted", 0, 0),
        (GlobalModel, "apply", "released", 1, 0),
        (coordinator, "evaluate", "applied", 1, 1),
    ],
)
def test_failure(cfg, tmp_path, monkeypatch, owner, method, status, released, version):
    output = tmp_path / "failure"

    def fail(*args):
        if method == "train":
            assert flatten(args[2]).equal(flatten(initialize(cfg)))
        raise ValueError("sensitive detail")

    monkeypatch.setattr(owner, method, fail)
    with pytest.raises(ValueError, match="sensitive detail"):
        run(cfg, output)
    row = read(output / "rounds.jsonl")
    summary = read(output / "summary.json")
    assert "sensitive detail" not in str(row)
    assert row["status"] == status
    assert summary["status"] == "failed"
    assert summary["attempted"] == 1
    assert summary["aborted"] == 1 - released
    assert summary["released"] == released
    assert summary["applied"] == summary["model_version"] == version
