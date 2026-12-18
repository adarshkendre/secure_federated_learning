from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .aggregation import Round, Upload
from .config import ExperimentConfig
from .data import Partition
from .models import check_vector, flatten, schema


@dataclass(frozen=True)
class Client:
    client_id: int
    data: Partition

    def train(
        self, context: Round, broadcast: nn.Linear, cfg: ExperimentConfig
    ) -> Upload:
        if context.layout != schema(broadcast) or self.client_id not in context.members:
            raise ValueError("Invalid broadcast")
        model = deepcopy(broadcast).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate)
        n = len(self.data.y)
        rng = np.random.default_rng([cfg.seed, 3, context.version, self.client_id])
        for _ in range(cfg.local_epochs):
            order = torch.from_numpy(rng.permutation(n).astype(np.int64))
            for batch in order.split(cfg.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(
                    model(self.data.x[batch]), self.data.y[batch]
                )
                loss.backward()
                optimizer.step()
        before = flatten(broadcast)
        delta = flatten(model) - before
        check_vector(delta, before.numel())
        return Upload(context, self.client_id, n, delta)
