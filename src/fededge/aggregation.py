from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .config import Weighting
from .models import check_vector, flatten, restore, schema


@dataclass(frozen=True)
class Round:
    round_id: str
    version: int
    layout: str
    members: tuple[int, ...]
    min_uploads: int | None = None
    min_recovery: int | None = None
    support: tuple[int, ...] = ()
    clip_radius: float | None = None
    min_hidden: int = 0
    max_colluding: int = 0


@dataclass(frozen=True)
class Upload:
    context: Round
    client_id: int
    samples: int
    delta: Tensor


def aggregate(
    context: Round,
    uploads: list[Upload],
    size: int,
    weighting: Weighting,
    *,
    responders: frozenset[int] = frozenset(),
) -> Tensor:
    cohort = set(context.members)
    minimum = len(cohort) if context.min_uploads is None else context.min_uploads
    if len(cohort) != len(context.members) or not 1 <= minimum <= len(uploads) <= len(
        cohort
    ):
        raise ValueError("Invalid cohort or insufficient uploads")
    if weighting != "uniform" and len(uploads) != len(cohort):
        raise ValueError("Sample-weighted baseline requires full participation")
    if len(uploads) - context.max_colluding < context.min_hidden:
        raise ValueError("Insufficient simulated hidden shares")
    if context.min_recovery is not None:
        if not 1 <= context.min_recovery <= len(responders) or not responders.issubset(
            {msg.client_id for msg in uploads}
        ):
            raise ValueError("Invalid or insufficient recovery responders")
    total = torch.zeros(size, dtype=torch.float64)
    samples = 0
    for msg in uploads:
        if msg.context != context or msg.client_id not in cohort:
            raise ValueError("Stale, duplicate or unauthorized upload")
        cohort.remove(msg.client_id)
        check_vector(msg.delta, size)
        if type(msg.samples) is not int or msg.samples <= 0:
            raise ValueError("Invalid sample count")
        samples += msg.samples
        if weighting == "uniform":
            total += msg.delta
        elif weighting == "sample_weighted_fedavg":
            total.add_(msg.delta, alpha=msg.samples)
        else:
            raise ValueError("Unknown weighting")
    denominator = len(context.members) if weighting == "uniform" else samples
    mean = (total / denominator).float()
    check_vector(mean, size)
    return mean


class GlobalModel:
    def __init__(self, model: nn.Linear):
        self.model = model
        self.version = 0
        self.applied: set[str] = set()

    def apply(self, context: Round, delta: Tensor) -> None:
        if (
            context.round_id in self.applied
            or context.version != self.version
            or context.layout != schema(self.model)
        ):
            raise ValueError("Repeated round, stale version or incompatible model")
        before = flatten(self.model)
        check_vector(delta, before.numel())
        restore(self.model, before + delta)
        self.applied.add(context.round_id)
        self.version += 1
