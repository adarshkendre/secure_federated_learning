from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .config import ExperimentConfig


@dataclass(frozen=True)
class Partition:
    x: Tensor
    y: Tensor
    ids: tuple[int, ...]


def make_data(cfg: ExperimentConfig) -> tuple[list[Partition], Partition]:
    rng = np.random.default_rng([cfg.seed, 1])
    n = cfg.train_size + cfg.public_size
    x = rng.standard_normal((n, cfg.features), dtype=np.float32)
    teacher = rng.standard_normal((cfg.features, cfg.classes), dtype=np.float32)
    y = (x @ teacher).argmax(axis=1).astype(np.int64)
    order = rng.permutation(n)

    def take(indices: np.ndarray) -> Partition:
        return Partition(
            torch.from_numpy(x[indices]),
            torch.from_numpy(y[indices]),
            tuple(indices.tolist()),
        )

    shards = np.array_split(order[: cfg.train_size], cfg.clients)
    return [take(s) for s in shards], take(order[cfg.train_size :])
