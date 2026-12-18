from pathlib import Path

import pytest
import torch

from fededge.config import ExperimentConfig, load_config
from fededge.data import make_data


@pytest.mark.parametrize(
    "change",
    [
        {"clients": 0},
        {"cohort_size": 7},
        {"train_size": 5},
        {"rounds": True},
        {"learning_rate": float("inf")},
        {"learning_rate": 0},
        {"aggregation": "secure"},
        {"aggregation": "simulated"},
        {"privacy": "dp"},
        {"weighting": "auto"},
        {"unexpected": 1},
        {"seed": -1},
    ],
)
def test_invalid(cfg, change):
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(cfg.model_dump() | change)


def test_duplicate_keys(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("aggregation: secure\naggregation: plain")
    with pytest.raises(ValueError, match="Duplicate"):
        load_config(path)


def test_partition(cfg):
    clients, public = make_data(cfg)
    again, holdout = make_data(cfg)
    assert len(clients) == 6
    assert sorted(len(c.ids) for c in clients) == [100] * 5 + [101]
    assert len(public.ids) == cfg.public_size
    ids = [i for part in [*clients, public] for i in part.ids]
    assert sorted(ids) == list(range(cfg.train_size + cfg.public_size))
    for a, b in zip([*clients, public], [*again, holdout], strict=True):
        assert a.ids == b.ids
        assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y)
    assert make_data(cfg.model_copy(update={"seed": 7}))[1].ids != public.ids
