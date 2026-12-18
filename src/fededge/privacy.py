"""Ideal Gaussian aggregate illustration only. Plain uploads have no DP guarantee."""

import math

import numpy as np
import torch
from torch import Tensor

from .config import AdaptiveClip, Noise

ORDERS = (1.25, 1.5, 2, 3, 4, 5, 8, 12, 16, 24, 32, 64, 128, 256)


def noisy_payload(clipped: Tensor, within: bool, noise: Noise) -> Tensor:
    # Independent OS-seeded simulation stream per upload. Never derive from run seed.
    rng = np.random.default_rng()
    scale = math.sqrt(noise.min_hidden)
    values = clipped.double().numpy() + rng.normal(
        0, noise.sum_std / scale, clipped.numel()
    )
    if noise.adaptive:
        bit = float(within) + rng.normal(0, noise.adaptive.indicator_std / scale)
        values = np.append(values, bit)
    return torch.from_numpy(values).float()


def next_radius(radius: float, noisy_fraction: float, cfg: AdaptiveClip) -> float:
    # Fixed-slot target. Bound the postprocessed statistic before taking a log step.
    fraction = max(0.0, min(1.0, noisy_fraction))
    log_c = math.log(radius) + cfg.rate * (cfg.target - fraction)
    if log_c >= math.log(cfg.maximum):
        return cfg.maximum
    if log_c <= math.log(cfg.minimum):
        return cfg.minimum
    return math.exp(log_c)


class BudgetStop(RuntimeError):
    """Next ideal aggregate would exceed the illustrative limit."""


class Ledger:
    """Store the coefficient of alpha in Gaussian RDP, without amplification."""

    def __init__(self, noise: Noise):
        self.noise = noise
        self.releases: set[str] = set()
        self.model = 0.0
        self.indicator = 0.0

    def costs(self, radius: float) -> tuple[float, float]:
        model = 0.5 * (2 * radius / self.noise.sum_std) ** 2
        adaptive = self.noise.adaptive
        indicator = 0.5 * (1 / adaptive.indicator_std) ** 2 if adaptive else 0.0
        return model, indicator

    def epsilon(self, coefficient: float) -> float:
        return min(
            alpha * coefficient - math.log(self.noise.delta) / (alpha - 1)
            for alpha in ORDERS
        )

    def preview(self, radius: float) -> float:
        m, b = self.costs(radius)
        return self.epsilon((self.model + m) + (self.indicator + b))

    def charge(self, release_id: str, radius: float) -> None:
        if release_id in self.releases:
            return
        m, b = self.costs(radius)
        self.model += m
        self.indicator += b
        self.releases.add(release_id)

    def report(self) -> dict:
        result = dict(
            scope="ideal_aggregate_only",
            status="illustrative_only",
            releases=len(self.releases),
            delta=self.noise.delta,
            model_rdp_per_order=self.model,
            indicator_rdp_per_order=self.indicator,
        )
        if self.releases:
            result["illustrative_epsilon"] = self.epsilon(self.model + self.indicator)
        return result
