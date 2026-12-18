from pathlib import Path

import pytest
import torch

from fededge.aggregation import Round, Upload, aggregate
from fededge.config import ExperimentConfig, load_config
from fededge.resources import estimate, feasible, trace
from fededge.scheduler import Scheduler


@pytest.fixture
def resource_cfg():
    return load_config(
        Path(__file__).resolve().parents[2] / "configs/resource_aware.yaml"
    )


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("min_uploads", 0),
        ("min_recovery", 7),
        ("policy", "random"),
        ("deadline_s", float("nan")),
        ("reserve_j", -1),
        ("control_bytes", -1),
    ],
)
def test_validation(resource_cfg, field, bad):
    settings = resource_cfg.model_dump()
    settings["resources"][field] = bad
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(settings)


def test_invalid_profile(resource_cfg):
    for field, bad in [
        ("upload_dropout", 1.1),
        ("availability", -0.1),
        ("up_bps", 0),
        ("train_w", -1),
    ]:
        settings = resource_cfg.model_dump()
        settings["resources"]["medium"][field] = bad
        with pytest.raises(ValueError):
            ExperimentConfig.model_validate(settings)
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(
            resource_cfg.model_dump() | {"weighting": "sample_weighted_fedavg"}
        )


def test_cost_and_floors(resource_cfg):
    r = resource_cfg.resources.model_copy(
        update={"control_bytes": 10, "recovery_s": 0.5, "deadline_s": 5.5}
    )
    d = r.low.model_copy(
        update={
            "down_bps": 880,
            "up_bps": 400,
            "train_s_per_epoch": 1.0,
            "train_w": 2.0,
            "radio_w": 1.0,
            "memory_bytes": r.required_memory_bytes,
        }
    )
    c = estimate(d, r, 100, 2)
    assert (c.down_s, c.train_s, c.up_s, c.seconds, c.energy_j) == (1, 2, 2, 5.5, 7.5)
    assert feasible(d, r, c, 8.5, True)
    assert not feasible(d, r, c, 8.49, True)
    assert not feasible(d, r, c, 9, False)
    assert not feasible(d.model_copy(update={"memory_bytes": 1}), r, c, 9, True)
    assert not feasible(d, r.model_copy(update={"deadline_s": 5.49}), c, 9, True)
    assert not feasible(d, r.model_copy(update={"recovery_s": 0.1}), c, 9, True)


def test_selection_and_ties(resource_cfg):
    r = resource_cfg.resources

    def make(policy):
        return Scheduler(r.model_copy(update={"policy": policy}), 42, 12, 3, 156, 2)

    ids = list(range(12))
    scheduler = make("fair")
    assert scheduler.select([1, 2], 1) == ()
    first = scheduler.select(ids, 1)
    assert first == make("cost").select(ids, 1)
    assert all(i % 3 == 2 for i in first)
    assert make("uniform").select(ids, 2) == make("uniform").select(ids, 2)
    for attempt in range(1, 5):
        for i in scheduler.select(ids, attempt):
            scheduler.invitations[i] += 1
    assert scheduler.invitations == [1] * 12
    assert [trace(42, a, 1, r.low) for a in range(10)] == [
        trace(42, a, 1, make("cost").r.low) for a in range(10)
    ]


def test_recovery_gate_and_fixed_divisor():
    ctx = Round("r", 0, "schema", (0, 1, 2), 2, 1)
    uploads = [Upload(ctx, i, 1, torch.tensor([3.0])) for i in (0, 1)]
    for responders in (frozenset(), frozenset({2})):
        with pytest.raises(ValueError):
            aggregate(ctx, uploads, 1, "uniform", responders=responders)
    assert aggregate(ctx, uploads, 1, "uniform", responders=frozenset({0})).item() == 2
    with pytest.raises(ValueError):
        aggregate(ctx, uploads[:1], 1, "uniform", responders=frozenset({0}))
