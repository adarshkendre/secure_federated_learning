"""Synthetic costs and paired exogenous traces. No training data enters this module."""

from dataclasses import dataclass

import numpy as np

from .config import Device, Resources

CLASSES = ("low", "medium", "high")


@dataclass(frozen=True)
class Trace:
    available: bool
    early: bool
    upload: bool
    recovery: bool


def trace(seed: int, attempt: int, index: int, device: Device) -> Trace:
    # Draw for every stage even when an earlier stage fails.
    draws = np.random.default_rng([seed, 4, attempt, index]).random(4)
    return Trace(
        bool(draws[0] < device.availability),
        bool(draws[1] < device.early_dropout),
        bool(draws[2] < device.upload_dropout),
        bool(draws[3] < device.recovery_dropout),
    )


@dataclass(frozen=True)
class Cost:
    down_s: float
    train_s: float
    up_s: float
    recovery_s: float
    energy_j: float

    @property
    def seconds(self) -> float:
        return self.down_s + self.train_s + self.up_s + self.recovery_s


def estimate(
    device: Device, r: Resources, payload: int, epochs: int, uplink: int | None = None
) -> Cost:
    down = 8 * (payload + r.control_bytes) / device.down_bps
    train = epochs * device.train_s_per_epoch
    up = 8 * (payload if uplink is None else uplink) / device.up_bps
    energy = (down + up + r.recovery_s) * device.radio_w + train * device.train_w
    return Cost(down, train, up, r.recovery_s, energy)


def feasible(
    device: Device, r: Resources, cost: Cost, remaining: float, available: bool
) -> bool:
    return (
        available
        and device.memory_bytes >= r.required_memory_bytes
        and remaining >= cost.energy_j + r.reserve_j
        and cost.seconds <= r.deadline_s
        and 8 * r.control_bytes / device.up_bps <= r.recovery_s
    )
