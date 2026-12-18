import math

import torch
from torch import Tensor, nn

from .config import ExperimentConfig
from .data import Partition


def initialize(cfg: ExperimentConfig) -> nn.Linear:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        return nn.Linear(cfg.features, cfg.classes, device="cpu", dtype=torch.float32)


def schema(model: nn.Linear) -> str:
    return f"linear-v1:float32:weight[{model.out_features},{model.in_features}],bias[{model.out_features}]"


def check_vector(vector: Tensor, size: int) -> None:
    if (
        vector.shape != (size,)
        or vector.dtype != torch.float32
        or vector.device.type != "cpu"
        or not torch.isfinite(vector).all()
    ):
        raise ValueError("Invalid dense model vector")


@torch.no_grad()
def flatten(model: nn.Linear) -> Tensor:
    return torch.cat((model.weight.flatten(), model.bias))


@torch.no_grad()
def restore(model: nn.Linear, vector: Tensor) -> None:
    split = model.weight.numel()
    check_vector(vector, split + model.bias.numel())
    model.weight.copy_(vector[:split].view_as(model.weight))
    model.bias.copy_(vector[split:])


@torch.no_grad()
def evaluate(model: nn.Linear, public: Partition) -> dict[str, float]:
    model.eval()
    scores = model(public.x)
    loss = nn.functional.cross_entropy(scores, public.y).item()
    if not math.isfinite(loss):
        raise ValueError("Nonfinite evaluation loss")
    return {
        "loss": loss,
        "accuracy": (scores.argmax(1) == public.y).sum().item() / len(public.y),
    }
