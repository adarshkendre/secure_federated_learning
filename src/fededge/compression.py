"""Public weight/bias strata and client-local error feedback."""

import math

import numpy as np
import torch
from torch import Tensor

from .config import Compression
from .models import check_vector


def shared_support(
    seed: int, attempt: int, weights: int, bias: int, k: int
) -> tuple[int, ...]:
    size = weights + bias
    if min(weights, bias) < 1 or not 1 <= k <= size:
        raise ValueError("Invalid support dimensions")
    if k == size:
        return tuple(range(size))
    rng = np.random.default_rng([seed, 6, attempt])
    # Randomized rounding preserves each stratum's expected proportional allocation.
    count, remainder = divmod(weights * k, size)
    count += int(rng.integers(size) < remainder)
    first = rng.choice(weights, count, replace=False)
    second = weights + rng.choice(bias, k - count, replace=False)
    return tuple(np.sort(np.concatenate((first, second))).tolist())


def model_support(
    seed: int, attempt: int, lengths: list[int], k: int
) -> tuple[int, ...]:
    if len(lengths) == 2:
        return shared_support(seed, attempt, *lengths, k)
    total = sum(lengths)
    if not 1 <= k <= total:
        raise ValueError("Invalid model support size")
    rng = np.random.default_rng([seed, 6, attempt])
    # A single randomized offset makes proportional quotas sum to exactly K.
    offset = int(rng.integers(total))
    start = 0
    result = []
    for length in lengths:
        end = start + length
        quota = (end * k + offset) // total - (start * k + offset) // total
        result.extend((start + rng.choice(length, quota, replace=False)).tolist())
        start = end
    return tuple(sorted(result))


def indices(support: tuple[int, ...], size: int) -> Tensor:
    if (
        not support
        or tuple(sorted(set(support))) != support
        or support[0] < 0
        or support[-1] >= size
    ):
        raise ValueError("Invalid shared coordinates")
    return torch.tensor(support, dtype=torch.long)


def scatter(values: Tensor, support: tuple[int, ...], size: int) -> Tensor:
    check_vector(values, len(support))
    out = values.new_zeros(size)
    out[indices(support, size)] = values
    return out


def clip_l2(vector: Tensor, radius: float) -> Tensor:
    check_vector(vector, vector.numel())
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Invalid clipping radius")
    norm = vector.double().norm().item()
    if norm <= radius:
        return vector.clone()
    result = (vector.double() * (radius / norm)).float()
    # Float32 rounding can push a boundary vector just outside the ball.
    if result.double().norm().item() > radius:
        result = torch.nextafter(result, torch.zeros_like(result))
    return result


def project(
    delta: Tensor, residual: Tensor | None, support: tuple[int, ...], cfg: Compression
) -> tuple[Tensor, Tensor]:
    check_vector(delta, delta.numel())
    if len(support) != cfg.k:
        raise ValueError("Wrong support length")
    if residual is not None:
        check_vector(residual, delta.numel())
    u = delta.clone() if residual is None else delta + cfg.gamma * residual
    check_vector(u, delta.numel())
    selected = indices(support, u.numel())
    projected = u[selected]
    # Remove the complete projection before clipping or noise can affect feedback.
    u[selected] = 0
    return projected, clip_l2(u, cfg.residual_bound)
