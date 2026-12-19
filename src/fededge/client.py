from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .aggregation import Round, Upload
from .compression import clip_l2, project
from .config import ExperimentConfig
from .data import Partition
from .models import check_vector, flatten, schema
from .privacy import noisy_payload


@dataclass
class Client:
    client_id: int
    data: Partition
    residual: torch.Tensor | None = None
    pending: tuple[Round, torch.Tensor] | None = None
    residual_layout: str | None = None

    def finish(self, context: Round, included: bool) -> None:
        if self.pending and self.pending[0] == context:
            if included:
                self.residual = self.pending[1]
                self.residual_layout = context.layout
            self.pending = None

    def train(
        self, context: Round, broadcast: nn.Module, cfg: ExperimentConfig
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
        if cfg.compression:
            if context.clip_radius is None or self.residual_layout not in (
                None,
                context.layout,
            ):
                raise ValueError("Invalid clipping or residual schema")
            if self.pending is not None:
                raise ValueError("Unresolved previous contribution")
            projected, candidate = project(
                delta, self.residual, context.support, cfg.compression
            )
            delta = clip_l2(projected, context.clip_radius)
            if cfg.noise:
                within = projected.double().norm().item() <= context.clip_radius
                delta = noisy_payload(delta, within, cfg.noise)
            check_vector(delta, cfg.upload_size)
            self.pending = (context, candidate)
        return Upload(context, self.client_id, n, delta)
