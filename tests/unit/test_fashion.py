import gzip
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from fededge import fashion
from fededge.compression import model_support
from fededge.config import ExperimentConfig, load_config
from fededge.data import make_data
from fededge.models import flatten, initialize, restore, schema

CFG = load_config(Path(__file__).resolve().parents[2] / "configs/fashion.yaml")


def test_idx_and_labels():
    images = struct.pack(">IIII", 2051, 2, 28, 28) + bytes(1568)
    labels = struct.pack(">II", 2049, 2) + bytes([0, 9])
    assert fashion.decode(gzip.compress(images), 2, True).shape == (2, 1, 28, 28)
    assert fashion.decode(gzip.compress(labels), 2, False).tolist() == [0, 9]
    for bad in (labels[:-1], labels[:-1] + bytes([10]), labels + b"X", bytes(10)):
        with pytest.raises(ValueError):
            fashion.decode(gzip.compress(bad), 2, False)


def test_download_explicit_and_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(fashion, "ROOT", tmp_path)
    monkeypatch.setattr(
        fashion, "urlopen", lambda *_args, **_kwargs: pytest.fail("unexpected network")
    )
    with pytest.raises(FileNotFoundError, match="--download"):
        fashion.prepare()
    (tmp_path / next(iter(fashion.FILES))).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        fashion.prepare()


@pytest.mark.parametrize(
    "change",
    [
        {"model": "linear"},
        {"features": 28},
        {"classes": 11},
        {"train_size": 60000},
        {"partition": "dirichlet"},
        {"alpha": 0.5},
        {"partition": "dirichlet", "alpha": 0},
    ],
)
def test_config(change):
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(CFG.model_dump() | change)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 1.0])
def test_partition_skew_and_coverage(alpha, monkeypatch):
    x = np.zeros((1600, 1, 28, 28), dtype=np.uint8)
    y = np.arange(1600) % 10
    monkeypatch.setattr(fashion, "load_arrays", lambda root: (x, y, x, y))
    iid, val = make_data(CFG)
    cfg = CFG.model_copy(update={"alpha": alpha, "partition": "dirichlet"})
    skew, val2 = make_data(cfg)
    repeat, _ = make_data(cfg)
    assert val.ids == val2.ids
    assert all(p.ids for p in skew)
    assert [p.ids for p in skew] == [p.ids for p in repeat]
    assert sorted(i for p in [*skew, val] for i in p.ids) == list(range(1600))

    def deviation(parts):
        return np.mean(
            [
                np.abs(np.bincount(p.y, minlength=10) / len(p.y) - 0.1).sum()
                for p in parts
            ]
        )

    assert deviation(skew) > deviation(iid)


def test_cnn_and_support():
    model = initialize(CFG)
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)
    assert schema(model).startswith("fashion-cnn-v1")
    vector = flatten(model)
    assert vector.numel() == CFG.dimension == 9098
    restore(model, vector + 1)
    assert torch.equal(flatten(model), vector + 1)
    lengths = [p.numel() for p in model.parameters()]
    for k in (1, 2275, 9098):
        support = model_support(42, 1, lengths, k)
        assert len(set(support)) == k and 0 <= min(support) <= max(support) < 9098
        assert support == model_support(42, 1, lengths, k)
    assert support == tuple(range(9098))
