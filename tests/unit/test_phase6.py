import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from PIL import Image

from fededge import models, vision
from fededge.ablation import Arm, summarize, variant
from fededge.artifacts import read_statistics
from fededge.config import ExperimentConfig, load_config

ROOT = Path(__file__).resolve().parents[2] / "configs"


def test_writer_split():
    writers = np.repeat(np.arange(10), np.arange(5, 15))
    parts = vision.writer_indices(writers, 4, 4, 20, 5)
    assert sum(map(len, parts[:-2])) == 20
    seen = set()
    for i, (a, b) in enumerate(
        zip(parts, vision.writer_indices(writers, 4, 4, 20, 5), strict=True)
    ):
        np.testing.assert_array_equal(a, b)
        assert len(a) == len(set(a)) > 0
        ids = set(writers[a])
        assert ids.isdisjoint(seen)
        seen.update(ids)
        if i < 4:
            assert len(ids) == 1
        else:
            assert len(a) == 5


@pytest.mark.parametrize("sizes", [(9, 10, 1), (2, 200, 1), (3, 2, 1), (2, 5, 100)])
def test_writer_capacity(sizes):
    with pytest.raises(ValueError):
        vision.writer_indices(np.repeat(np.arange(10), 5), 42, *sizes)


@pytest.mark.parametrize(
    "dataset,channels,side", [("cifar10", 3, 32), ("femnist", 1, 28)]
)
def test_schema(dataset, channels, side):
    cfg = load_config(ROOT / f"{dataset}.yaml")
    model = models.initialize(cfg)
    assert model(torch.ones(2, channels, side, side)).shape == (2, cfg.classes)
    assert models.schema(model).startswith(dataset)
    v = models.flatten(model)
    assert v.numel() == cfg.dimension
    models.restore(model, v + 1)
    assert torch.equal(models.flatten(model), v + 1)
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(
            cfg.model_dump() | {"partition": "writer" if channels == 3 else "iid"}
        )
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(cfg.model_dump() | {"features": 10})


def test_cache_and_download_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "ROOT", tmp_path)

    def mock(url, timeout):
        assert vision.SOURCES["femnist"][1] in url
        return io.BytesIO(b"invalid")

    monkeypatch.setattr(vision, "urlopen", mock)
    with pytest.raises(FileNotFoundError):
        vision.prepare("femnist")
    with pytest.raises(ValueError, match="SHA-256"):
        vision.prepare("femnist", True)
    assert not list((tmp_path / "femnist").iterdir())
    (tmp_path / "femnist/train.parquet").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        vision.prepare("femnist")


def test_bad_image_and_label(tmp_path, monkeypatch):
    buf = io.BytesIO()
    Image.new("L", (27, 28)).save(buf, format="PNG")
    with pytest.raises(ValueError, match="dimensions"):
        vision.images([{"bytes": buf.getvalue()}], False)
    monkeypatch.setattr(vision, "verify", lambda *args: None)

    class Fake:
        def read(self, **kwargs):
            return pa.table({"label": [10] * 10000, "img": [b""] * 10000})

    monkeypatch.setattr(vision.pq, "ParquetFile", lambda path: Fake())
    with pytest.raises(ValueError, match="class"):
        vision.table("cifar10", "test", tmp_path)


def test_pairing():
    records = {
        "reference": {1: {"x": 2}, 2: {"x": 4}, 3: {"x": None}},
        "other": {3: {"x": 8}, 2: {"x": 5}, 1: {"x": 1}},
    }
    ref, arm = summarize(records)
    assert ref["mean"] == 3 and ref["sd"] == pytest.approx(2**0.5)
    assert arm["paired_mean"] == 0 and arm["paired_sd"] == pytest.approx(2**0.5)
    assert arm["n"] == 3 and arm["pairs"] == 2
    records["other"].pop(3)
    with pytest.raises(ValueError, match="pairing"):
        summarize(records)


def test_isolate_arms():
    base = load_config(ROOT / "fashion_extended.yaml")
    dense = variant(base, Arm(fraction=1.0), 43)
    assert dense.compression.k == base.dimension and dense.resources == base.resources
    assert base.compression.k == 910 and base.seed == 42
    with pytest.raises(ValueError):
        variant(base, Arm(fixed_clip=True), 43)
    swap = variant(base, Arm(swap_early_recovery=True), 42)
    assert swap.resources.low.early_dropout == base.resources.low.recovery_dropout
    assert swap.resources.low.recovery_dropout == base.resources.low.early_dropout


@pytest.mark.parametrize("arm,value", [("=bad", 1), ("reference", "nan")])
def test_unsafe_statistics(tmp_path, arm, value):
    path = tmp_path / "ablation.csv"
    path.write_text(
        f"arm,metric,n,mean,sd,pairs,paired_mean,paired_sd\n{arm},applied,1,{value},,1,0,\n"
    )
    with pytest.raises(ValueError):
        read_statistics(path)
