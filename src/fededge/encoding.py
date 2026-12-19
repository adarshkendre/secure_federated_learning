"""Noise-free numerical experiment. Modular arithmetic provides no secrecy."""

import torch
from torch import Tensor

from .config import FixedPoint
from .models import check_vector


def encode(values: Tensor, policy: FixedPoint, radius: float) -> Tensor:
    check_vector(values, values.numel())
    if values.double().norm().item() > radius or policy.headroom(1, radius) < 0:
        raise ValueError("Outside fixed-point encoding bounds")
    signed = torch.round(values.double() * policy.scale).to(torch.int64)
    return signed.remainder(policy.modulus)


def decode_mean(residues: Tensor, policy: FixedPoint, denominator: int) -> Tensor:
    if (
        denominator <= 0
        or residues.dtype != torch.int64
        or residues.ndim != 1
        or (residues < 0).any()
        or (residues >= policy.modulus).any()
    ):
        raise ValueError("Invalid modular sum")
    half = policy.modulus // 2
    if policy.modulus % 2 == 0 and (residues == half).any():
        raise ValueError("Ambiguous half-modulus")
    signed = torch.where(residues > half, residues - policy.modulus, residues)
    return (signed.double() / (policy.scale * denominator)).float()
