from dataclasses import replace

import pytest
import torch

from fededge.aggregation import Round, Upload
from fededge.config import FixedPoint
from fededge.encoding import decode_mean, encode
from fededge.protocol import GateFailure, ThresholdOracle

CTX = Round("r1", 0, "linear", (0, 1, 2), 2, 1, (0, 2), 1.0)
FP = FixedPoint(scale=100, modulus=1024)


def message(i=0, ctx=CTX):
    return Upload(ctx, i, 1, torch.tensor([-0.5, 0.25]))


@pytest.mark.parametrize(
    ("ctx", "count", "responses", "phase"),
    [
        (CTX, 1, {0}, "upload"),
        (replace(CTX, min_hidden=2, max_colluding=1), 2, {0}, "hidden_shares"),
        (CTX, 2, set(), "recovery"),
    ],
)
def test_gate_failures_terminal(ctx, count, responses, phase):
    oracle = ThresholdOracle(2, 3)
    with pytest.raises(GateFailure, match=phase):
        oracle.release(
            ctx, [message(i, ctx) for i in range(count)], frozenset(responses)
        )
    assert oracle.pending is None and oracle.version == 0
    with pytest.raises(ValueError):
        oracle.recover(ctx)
    with pytest.raises(ValueError):
        oracle.begin(ctx)
    oracle.begin(replace(ctx, round_id="retry"))


def test_freeze_and_replay():
    oracle = ThresholdOracle(2, 3)
    oracle.begin(CTX)
    oracle.accept(message())
    for bad in (
        message(),
        message(4),
        message(1, replace(CTX, version=1)),
        message(1, replace(CTX, support=(1, 2))),
        message(1, replace(CTX, layout="bad")),
        message(1, replace(CTX, round_id="old")),
        replace(message(1), delta=torch.tensor([float("inf"), 0.0])),
        replace(message(1), delta=torch.ones(1)),
    ):
        with pytest.raises(ValueError):
            oracle.accept(bad)
    with pytest.raises(ValueError):
        oracle.respond(CTX, 0)
    oracle.accept(message(1))
    oracle.freeze(CTX)
    with pytest.raises(ValueError):
        oracle.accept(message(2))
    with pytest.raises(ValueError):
        oracle.respond(CTX, 2)
    oracle.respond(CTX, 0)
    with pytest.raises(ValueError):
        oracle.respond(CTX, 0)
    receipt = oracle.finalize(CTX)
    assert receipt.included == {0, 1} and receipt.responders == 1
    receipt.mean.zero_()
    torch.testing.assert_close(oracle.recover(CTX).mean, message().delta * 2 / 3)
    with pytest.raises(ValueError):
        oracle.finalize(CTX)
    with pytest.raises(ValueError):
        oracle.abort(CTX)
    with pytest.raises(ValueError):
        oracle.begin(replace(CTX, round_id="next"))
    oracle.acknowledge(CTX)
    with pytest.raises(ValueError):
        oracle.acknowledge(CTX)
    with pytest.raises(ValueError):
        oracle.begin(replace(CTX, round_id="new"))
    with pytest.raises(ValueError):
        oracle.begin(replace(CTX, version=1))
    assert oracle.version == 1


@pytest.mark.parametrize("modulus", [1001, 1024, 2**32])
def test_modular_sum(modulus):
    policy = FixedPoint(scale=100, modulus=modulus)
    oracle = ThresholdOracle(2, 3, policy)
    values = [torch.tensor([-0.716, 0.214]), torch.tensor([-0.721, -0.521])]
    result = oracle.release(
        CTX,
        [replace(message(i), delta=v) for i, v in enumerate(values)],
        frozenset({0}),
    )
    torch.testing.assert_close(result.mean, torch.tensor([-1.44, -0.31]) / 3)
    assert (result.mean - sum(values) / 3).abs().max().item() <= 0.5 / policy.scale


def test_signed_boundaries_and_headroom():
    policy = FixedPoint(scale=1, modulus=16)
    x = torch.tensor([-7.0, 7.0, 0.0])
    assert torch.equal(decode_mean(torch.tensor([9, 7, 0]), policy, 1), x)
    for value in (8, -1, 16):
        with pytest.raises(ValueError):
            decode_mean(torch.tensor([value]), policy, 1)
    with pytest.raises(ValueError):
        encode(torch.tensor([1.1]), FP, 1.0)
    with pytest.raises(ValueError):
        ThresholdOracle(2, 3, FixedPoint(scale=100, modulus=600)).begin(CTX)
    assert FixedPoint(scale=100, modulus=601).headroom(3, 1.0) == 0


@pytest.mark.parametrize("scale", [64, 1000, 10000])
def test_precision_sweep(scale):
    policy = FixedPoint(scale=scale, modulus=65536)
    generator = torch.Generator().manual_seed(42)
    # Synthetic numerical fixture independent of all client data.
    vectors = (torch.rand((6, 128), generator=generator) - 0.5) / 32
    residues = torch.stack([encode(v, policy, 0.25) for v in vectors])
    decoded = decode_mean(residues.sum(0).remainder(policy.modulus), policy, 6)
    error = (decoded.double() - vectors.double().mean(0)).abs().max().item()
    assert error <= 0.5 / scale + torch.finfo(torch.float32).eps
