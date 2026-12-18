import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from fededge.aggregation import Round, Upload, aggregate
from fededge.compression import clip_l2, project, scatter, shared_support
from fededge.config import ExperimentConfig, load_config
from fededge.privacy import ORDERS, Ledger, next_radius, noisy_payload


@pytest.fixture
def sim():
    return load_config(
        Path(__file__).resolve().parents[2] / "configs/noise_simulation.yaml"
    )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("compression.k", 40),
        ("compression.k", 0),
        ("compression.gamma", 1.1),
        ("compression.clip_radius", 0),
        ("compression.residual_bound", -1),
        ("noise.min_hidden", 5),
        ("noise.delta", 1),
        ("noise.sum_std", 0),
        ("noise.adaptive.minimum", 0.26),
        ("noise.adaptive.indicator_std", 0),
        ("privacy", "none"),
        ("compression", None),
        ("noise", None),
    ],
)
def test_reject_invalid(sim, path, value):
    raw = sim.model_dump()
    target = raw
    *parts, key = path.split(".")
    for part in parts:
        target = target[part]
    target[key] = value
    with pytest.raises(ValueError):
        ExperimentConfig.model_validate(raw)


def test_shared_strata():
    for k in range(1, 40):
        support = shared_support(42, 1, 36, 3, k)
        assert len(set(support)) == len(support) == k
        assert support == shared_support(42, 1, 36, 3, k)
        assert 0 <= min(support) <= max(support) < 39
        assert abs(sum(i >= 36 for i in support) - k * 3 / 39) < 1
    assert support == tuple(range(39))
    assert shared_support(42, 1, 36, 3, 10) != shared_support(42, 2, 36, 3, 10)


def test_projection_before_clipping_and_feedback(sim):
    cfg = sim.compression.model_copy(
        update={"gamma": 0.5, "k": 2, "residual_bound": 2.0}
    )
    p, candidate = project(
        torch.tensor([3.0, 99.0, 4.0, 0.0]),
        torch.tensor([0.0, 2.0, 0.0, 0.0]),
        (0, 2),
        cfg,
    )
    assert p.tolist() == [3.0, 4.0]
    assert candidate.tolist() == [0.0, 2.0, 0.0, 0.0]
    torch.testing.assert_close(
        scatter(clip_l2(p, 1.0), (0, 2), 4), torch.tensor([0.6, 0.0, 0.8, 0.0])
    )
    p, next_candidate = project(torch.zeros(4), candidate, (1, 3), cfg)
    assert p.tolist() == [1.0, 0.0]
    assert not next_candidate.any()
    assert candidate.tolist() == [0.0, 2.0, 0.0, 0.0]


def test_clip_and_support_validation():
    assert clip_l2(torch.tensor([3.0, 4.0]), 1.0).double().norm().item() <= 1.0
    assert not clip_l2(torch.zeros(4), 1.0).any()
    assert clip_l2(torch.tensor([1e30, 1e30]), 1.0).norm() <= 1.000001
    for x in (math.nan, math.inf):
        with pytest.raises(ValueError):
            clip_l2(torch.tensor([x]), 1.0)
    for indices in [(0, 0), (-1, 1), (0, 4), (2, 1)]:
        with pytest.raises(ValueError):
            scatter(torch.ones(2), indices, 4)


def test_hidden_gate_and_mismatched_support():
    ctx = Round(
        "a",
        0,
        "schema",
        (0, 1),
        min_uploads=1,
        support=(1,),
        min_hidden=1,
        max_colluding=1,
    )
    msg = Upload(ctx, 0, 1, torch.ones(1))
    with pytest.raises(ValueError, match="hidden"):
        aggregate(ctx, [msg], 1, "uniform")
    with pytest.raises(ValueError, match="Stale"):
        aggregate(
            ctx,
            [msg, replace(msg, client_id=1, context=replace(ctx, support=(0,)))],
            1,
            "uniform",
        )


def test_noise_variance_and_independence(sim):
    blank = torch.zeros(50000)
    shares = torch.stack([noisy_payload(blank, True, sim.noise) for _ in range(6)])
    assert shares.shape == (6, 50001)
    assert not torch.equal(shares[0], shares[1])
    assert shares[0, :-1].var().item() == pytest.approx(0.5**2 / 4, rel=0.04)
    assert shares[:, :-1].mean(0).var().item() == pytest.approx(
        0.5**2 / 4 / 6, rel=0.04
    )


def test_ledger(sim):
    ledger = Ledger(sim.noise)
    assert "illustrative_epsilon" not in ledger.report()
    expected = min(a * (0.5 + 0.125) - math.log(1e-5) / (a - 1) for a in ORDERS)
    assert ledger.preview(0.25) == pytest.approx(expected)
    assert not ledger.releases
    ledger.charge("a", 0.25)
    ledger.charge("a", 0.25)
    assert ledger.report()["illustrative_epsilon"] == pytest.approx(expected)
    assert ledger.preview(0.1) > expected
    assert ledger.preview(0.1) < ledger.preview(0.25)
    fixed = Ledger(sim.noise.model_copy(update={"adaptive": None}))
    assert fixed.preview(0.25) < expected
    assert fixed.costs(0.25) == (0.5, 0.0)


def test_adaptive_clamps(sim):
    a = sim.noise.adaptive
    assert next_radius(0.25, 0.0, a) > 0.25 > next_radius(0.25, 1.0, a)
    assert next_radius(0.5, -100.0, a) == 0.5
    assert next_radius(0.1, 100.0, a) == 0.1
