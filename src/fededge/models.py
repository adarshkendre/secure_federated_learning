import math

import torch
from torch import Tensor, nn

from .config import ExperimentConfig
from .data import Partition


def initialize(cfg: ExperimentConfig) -> nn.Module:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        if cfg.model == "rgb_cnn":
            layers: list[nn.Module] = []
            for a, b in [(3, 16), (16, 32), (32, 64)]:
                layers.extend(
                    [
                        nn.Conv2d(a, b, 3, stride=2, padding=1, bias=False),
                        nn.GroupNorm(4, b),
                        nn.ReLU(),
                    ]
                )
            return nn.Sequential(
                *layers, nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, 10)
            )
        if cfg.model == "cnn":
            return nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(8, 16, 3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Flatten(),
                nn.Linear(16 * 7 * 7, cfg.classes),
            )
        return nn.Linear(cfg.features, cfg.classes, device="cpu", dtype=torch.float32)


def schema(model: nn.Module) -> str:
    if not isinstance(model, nn.Linear):
        name = (
            "cifar10-gn"
            if model[0].in_channels == 3
            else ("femnist" if model[-1].out_features == 62 else "fashion")
        )
        return f"{name}-cnn-v1:float32:" + ",".join(
            f"{name}{list(p.shape)}" for name, p in model.named_parameters()
        )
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
def flatten(model: nn.Module) -> Tensor:
    return torch.cat([p.flatten() for p in model.parameters()])


@torch.no_grad()
def restore(model: nn.Module, vector: Tensor) -> None:
    lengths = [p.numel() for p in model.parameters()]
    check_vector(vector, sum(lengths))
    for p, part in zip(model.parameters(), vector.split(lengths), strict=True):
        p.copy_(part.view_as(p))


@torch.no_grad()
def evaluate(model: nn.Module, public: Partition) -> dict[str, float]:
    model.eval()
    scores = torch.cat([model(batch) for batch in public.x.split(256)])
    loss = nn.functional.cross_entropy(scores, public.y).item()
    if not math.isfinite(loss):
        raise ValueError("Nonfinite evaluation loss")
    return {
        "loss": loss,
        "accuracy": (scores.argmax(1) == public.y).sum().item() / len(public.y),
    }
