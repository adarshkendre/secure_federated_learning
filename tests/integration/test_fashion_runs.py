import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from streamlit.testing.v1 import AppTest

from fededge import benchmark, experiments, fashion
from fededge.artifacts import discover
from fededge.config import load_config
from fededge.experiments import run

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src/fededge/dashboard.py"


def test_dashboard_empty_and_malformed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "runs/broken"
    path.mkdir(parents=True)
    (path / "manifest.json").write_text("{")
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert not app.exception and "No completed" in app.info[0].value


def test_sanitized_real_run(cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "runs/demo"
    run(cfg, out)
    path = out / "summary.json"
    summary = json.loads(path.read_text())
    path.write_text(
        json.dumps(summary | {"private_updates": "SECRET", "residual": "SECRET"})
    )
    runs, skipped = discover(tmp_path / "runs")
    assert skipped == 0 and "SECRET" not in repr(runs) and "seed" not in repr(runs)
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert not app.exception and len(app.get("plotly_chart")) == 2
    assert len(app.get("download_button")) == 2
    path.write_text(json.dumps(summary | {"attempted": 100}))
    assert discover(tmp_path / "runs") == ({}, 1)


def test_offline_compare_and_dashboard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(4)
    x = rng.integers(256, size=(80, 1, 28, 28), dtype=np.uint8)
    y = np.arange(80) % 10
    monkeypatch.setattr(
        fashion, "load_arrays", lambda root: (x[:60], y[:60], x[60:], y[60:])
    )
    monkeypatch.setattr(benchmark, "prepare", lambda download: assert_offline(download))
    base = load_config(ROOT / "configs/fashion.yaml").model_dump()
    base.update(
        train_size=48, public_size=12, rounds=2, local_epochs=1, target_accuracy=0.0
    )
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    path = tmp_path / "study.yaml"
    path.write_text("base: base.yaml\nseeds: [42]\nalphas: [0.1]\npolicies: [fair]\n")
    output = tmp_path / "runs/study"
    assert benchmark.compare(path, output)["runs"] == 4
    assert len((output / "comparison.csv").read_text().splitlines()) == 5
    runs, skipped = discover(tmp_path / "runs")
    assert len(runs) == 4 and not skipped
    for item in runs.values():
        assert 0 <= item.overview["test_accuracy"] <= 1
        assert item.settings["target_attempt"] == 1
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert not app.exception
    app.multiselect[0].select(list(runs)[1]).run(timeout=30)
    assert not app.exception and len(app.get("plotly_chart")) >= 10
    app.radio[0].set_value("Cumulative host seconds").run(timeout=30)
    assert not app.exception
    with pytest.raises(ValueError, match="already exists"):
        benchmark.compare(path, output)


def assert_offline(download):
    assert not download


def test_dashboard_all_aborted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(ROOT / "configs/resource_aware.yaml")
    settings = cfg.resources.model_copy(update={"deadline_s": 0.001})
    run(cfg.model_copy(update={"resources": settings}), tmp_path / "runs/impossible")
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert not app.exception and app.warning
    assert app.metric[0].value == "—"
    assert any("No public evaluation" in item.value for item in app.info)


def test_official_test_only_after_final_round(tmp_path, monkeypatch):
    cfg = load_config(ROOT / "configs/fashion.yaml").model_copy(
        update={
            "train_size": 48,
            "public_size": 12,
            "resources": None,
            "rounds": 3,
            "target_accuracy": 1.0,
        }
    )
    x = np.zeros((70, 1, 28, 28), dtype=np.uint8)
    y = np.arange(70) % 10
    monkeypatch.setattr(
        fashion, "load_arrays", lambda root: (x[:60], y[:60], x[60:], y[60:])
    )
    original = experiments.evaluate
    calls = []

    def final(model, holdout):
        calls.append(len(holdout.y))
        assert len((tmp_path / "final/rounds.jsonl").read_text().splitlines()) == 3
        return original(model, holdout)

    monkeypatch.setattr(experiments, "evaluate", final)
    result = run(cfg, tmp_path / "final")
    assert (
        calls == [10] and not result["target_reached"] and "first_target" not in result
    )


def test_final_evaluation_failure_recorded(tmp_path, monkeypatch):
    cfg = load_config(ROOT / "configs/fashion.yaml").model_copy(
        update={"train_size": 48, "public_size": 12, "resources": None, "rounds": 1}
    )
    x = np.zeros((70, 1, 28, 28), dtype=np.uint8)
    y = np.arange(70) % 10
    monkeypatch.setattr(
        fashion, "load_arrays", lambda root: (x[:60], y[:60], x[60:], y[60:])
    )

    def fail(*args):
        raise ValueError("invalid final evaluation")

    monkeypatch.setattr(experiments, "evaluate", fail)
    with pytest.raises(ValueError, match="invalid final"):
        run(cfg, tmp_path / "failed")
    summary = json.loads((tmp_path / "failed/summary.json").read_text())
    assert (
        summary["status"] == "failed"
        and summary["applied"] == 1
        and "test" not in summary
    )
