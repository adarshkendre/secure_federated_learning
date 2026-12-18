from dataclasses import replace

import pytest
import torch

from fededge.aggregation import GlobalModel, Round, Upload, aggregate
from fededge.client import Client
from fededge.coordinator import Coordinator
from fededge.data import make_data
from fededge.models import flatten, initialize, restore, schema

CTX = Round("run/1", 0, "layout", (0, 1))
A = Upload(CTX, 0, 1, torch.tensor([1.0, -1.0]))
B = Upload(CTX, 1, 3, torch.tensor([5.0, 3.0]))


def test_reproducible_selection_and_abort(cfg, monkeypatch):
    shards, public = make_data(cfg)
    clients = [Client(i, data) for i, data in enumerate(shards)]
    cohorts = []

    def reject(self, context, broadcast, config):
        cohorts.append(context.members)
        raise ValueError("abort")

    monkeypatch.setattr(Client, "train", reject)
    for run_id in ["first", "second"]:
        server = Coordinator(cfg, run_id, clients, public)
        before = flatten(server.state.model)
        records = []
        for _ in range(3):
            with pytest.raises(ValueError, match="abort"):
                server.step(records.append)
        assert len({row["round_id"] for row in records}) == 3
        assert all(row["status"] == "aborted" for row in records)
        assert server.state.version == 0
        assert torch.equal(before, flatten(server.state.model))
    assert cohorts[:3] == cohorts[3:]
    assert all(len(set(group)) == cfg.cohort_size for group in cohorts)


def test_means():
    assert torch.equal(aggregate(CTX, [A, B], 2, "uniform"), torch.tensor([3.0, 1.0]))
    assert torch.equal(
        aggregate(CTX, [A, B], 2, "sample_weighted_fedavg"), torch.tensor([4.0, 2.0])
    )


@pytest.mark.parametrize(
    "uploads",
    [
        [A],
        [A, A],
        [A, replace(B, client_id=4)],
        [A, replace(B, context=replace(CTX, version=1))],
        [A, replace(B, context=replace(CTX, layout="other"))],
        [A, replace(B, context=replace(CTX, round_id="old"))],
        [A, replace(B, samples=0)],
        [A, replace(B, delta=torch.ones(2, 1))],
        [A, replace(B, delta=torch.ones(2, dtype=torch.float64))],
        [A, replace(B, delta=torch.tensor([float("nan"), 1.0]))],
    ],
)
def test_invalid_uploads(uploads):
    with pytest.raises(ValueError):
        aggregate(CTX, uploads, 2, "uniform")


def test_apply_once(cfg):
    model = initialize(cfg)
    state = GlobalModel(model)
    before = flatten(model)
    ctx = replace(CTX, layout=schema(model))
    delta = torch.ones_like(before)
    for invalid in (delta[:-1], delta * float("inf")):
        with pytest.raises(ValueError):
            state.apply(ctx, invalid)
        assert torch.equal(flatten(model), before)
    state.apply(ctx, delta)
    for replay in (
        ctx,
        replace(ctx, version=1),
        replace(ctx, round_id="new"),
        replace(ctx, version=1, round_id="new", layout="bad"),
    ):
        with pytest.raises(ValueError):
            state.apply(replay, delta)
    assert state.version == 1
    assert torch.equal(flatten(model), before + delta)
    restore(model, before)
    assert torch.equal(flatten(model), before)


def test_local_sgd_direction_and_isolation(cfg):
    cfg = cfg.model_copy(update={"local_epochs": 1, "batch_size": 200})
    data = make_data(cfg)[0][0]
    model = initialize(cfg)
    before = flatten(model)
    ctx = replace(CTX, layout=schema(model))
    client = Client(0, data)
    msg = client.train(ctx, model, cfg)
    assert torch.equal(before, flatten(model))
    assert torch.equal(msg.delta, client.train(ctx, model, cfg).delta)
    loss = torch.nn.functional.cross_entropy(model(data.x), data.y)
    grads = torch.autograd.grad(loss, tuple(model.parameters()))
    expected = -cfg.learning_rate * torch.cat([g.flatten() for g in grads])
    torch.testing.assert_close(msg.delta, expected, atol=1e-7, rtol=1e-5)
