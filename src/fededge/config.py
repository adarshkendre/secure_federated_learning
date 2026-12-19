import math
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

Weighting = Literal["uniform", "sample_weighted_fedavg"]


Probability = Annotated[float, Field(ge=0, le=1)]


class Settings(BaseModel):
    model_config = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )


class Device(Settings):
    down_bps: PositiveFloat
    up_bps: PositiveFloat
    memory_bytes: PositiveInt
    energy_j: NonNegativeFloat
    train_s_per_epoch: PositiveFloat
    train_w: PositiveFloat
    radio_w: PositiveFloat
    availability: Probability = 1.0
    early_dropout: Probability = 0.0
    upload_dropout: Probability = 0.0
    recovery_dropout: Probability = 0.0


class Resources(Settings):
    policy: Literal["uniform", "cost", "fair"]
    deadline_s: PositiveFloat
    required_memory_bytes: PositiveInt
    reserve_j: NonNegativeFloat
    min_uploads: PositiveInt
    min_recovery: PositiveInt
    recovery_s: PositiveFloat
    control_bytes: NonNegativeInt
    low: Device
    medium: Device
    high: Device


class Compression(Settings):
    k: PositiveInt
    gamma: Probability
    residual_bound: PositiveFloat
    clip_radius: PositiveFloat


class AdaptiveClip(Settings):
    minimum: PositiveFloat
    maximum: PositiveFloat
    target: Probability
    rate: PositiveFloat
    indicator_std: PositiveFloat


class Noise(Settings):
    sum_std: PositiveFloat
    min_hidden: PositiveInt
    max_colluding: NonNegativeInt
    delta: float = Field(gt=0, lt=1)
    illustrative_budget: PositiveFloat
    adaptive: AdaptiveClip | None = None


class FixedPoint(Settings):
    scale: int = Field(ge=1, le=2**31)
    modulus: int = Field(ge=3, le=2**32)

    def headroom(self, cohort: int, radius: float) -> int:
        scaled = radius * self.scale
        if not math.isfinite(scaled) or scaled <= 0 or cohort < 1:
            raise ValueError("Invalid fixed-point range")
        return (self.modulus - 1) // 2 - cohort * math.ceil(scaled)


class ExperimentConfig(Settings):
    seed: int = Field(ge=0, lt=2**32)
    dataset: Literal["synthetic", "fashion_mnist", "femnist", "cifar10"]
    partition: Literal["iid", "dirichlet", "writer"]
    alpha: float | None = Field(default=None, ge=0.01, le=100)
    model: Literal["linear", "cnn", "rgb_cnn"]
    target_accuracy: Probability | None = None
    clients: PositiveInt
    cohort_size: PositiveInt
    rounds: PositiveInt
    train_size: PositiveInt
    public_size: PositiveInt
    features: PositiveInt
    classes: int = Field(ge=2)
    local_epochs: PositiveInt
    batch_size: PositiveInt
    learning_rate: PositiveFloat
    aggregation: Literal["plain", "simulated"]
    fixed_point: FixedPoint | None = None
    weighting: Weighting
    privacy: Literal["none", "gaussian_simulation"]
    resources: Resources | None = None
    compression: Compression | None = None
    noise: Noise | None = None

    @model_validator(mode="after")
    def check_sizes(self) -> Self:
        if (self.partition == "dirichlet") != (self.alpha is not None):
            raise ValueError("Specify alpha only for Dirichlet partitioning")
        if (self.partition == "writer") != (self.dataset == "femnist"):
            raise ValueError(
                "Native writer partitions are required exclusively for FEMNIST"
            )
        if self.dataset == "femnist":
            if (self.model, self.features, self.classes) != (
                "cnn",
                784,
                62,
            ) or self.clients > 3595:
                raise ValueError(
                    "FEMNIST requires the 62-class grayscale CNN and two held-out writers"
                )
        elif self.dataset == "cifar10":
            if (self.model, self.features, self.classes) != (
                "rgb_cnn",
                3072,
                10,
            ) or self.train_size + self.public_size > 50000:
                raise ValueError(
                    "CIFAR-10 needs rgb_cnn, 3072 features, 10 classes and at most 50000 train plus validation rows"
                )
        elif self.dataset == "fashion_mnist":
            if (self.model, self.features, self.classes) != (
                "cnn",
                784,
                10,
            ) or self.train_size + self.public_size > 60000:
                raise ValueError(
                    "Fashion-MNIST needs cnn, 784 features, 10 classes and at most 60000 train plus validation rows"
                )
        elif self.model != "linear":
            raise ValueError("Synthetic data requires the linear model")
        if self.aggregation == "simulated" and self.resources is None:
            raise ValueError(
                "Simulated aggregation requires explicit resource thresholds"
            )
        if self.fixed_point:
            if self.aggregation != "simulated" or not self.compression or self.noise:
                raise ValueError(
                    "Fixed point requires clipped, noise-free simulated aggregation"
                )
            if (
                self.fixed_point.headroom(
                    self.cohort_size, self.compression.clip_radius
                )
                < 0
            ):
                raise ValueError("Insufficient signed modulus headroom for full cohort")
        if not self.cohort_size <= self.clients <= self.train_size:
            raise ValueError("Require cohort_size <= clients <= train_size")
        if self.resources:
            r = self.resources
            if max(r.min_uploads, r.min_recovery) > self.cohort_size:
                raise ValueError("Upload and recovery minima must each fit the cohort")
            if self.weighting != "uniform":
                raise ValueError("Resource experiments require fixed uniform weighting")
        if self.compression:
            if self.weighting != "uniform" or self.compression.k > self.dimension:
                raise ValueError(
                    "Compression requires uniform weighting and K <= dimension"
                )
        if (self.privacy == "gaussian_simulation") != (self.noise is not None):
            raise ValueError(
                "Gaussian simulation requires explicit matching noise settings"
            )
        if self.noise:
            if not self.compression:
                raise ValueError(
                    "Noise requires an explicit compression and clipping policy"
                )
            minimum = self.resources.min_uploads if self.resources else self.cohort_size
            if self.noise.min_hidden + self.noise.max_colluding > minimum:
                raise ValueError(
                    "Infeasible hidden-share assumption at minimum uploads"
                )
            a = self.noise.adaptive
            if a and not a.minimum <= self.compression.clip_radius <= a.maximum:
                raise ValueError("Initial clip radius outside adaptive bounds")
        return self

    @property
    def dimension(self) -> int:
        if self.model == "rgb_cnn":
            return (
                sum((9 * a + 2) * b for a, b in [(3, 16), (16, 32), (32, 64)])
                + (64 * 4 + 1) * 10
            )
        if self.model == "cnn":
            return 8 * (9 + 1) + 16 * (8 * 9 + 1) + self.classes * (16 * 7 * 7 + 1)
        return self.classes * (self.features + 1)

    @property
    def upload_size(self) -> int:
        k = self.compression.k if self.compression else self.dimension
        return k + int(bool(self.noise and self.noise.adaptive))

    @property
    def upload_bytes(self) -> int:
        if self.fixed_point:
            return self.upload_size * (
                ((self.fixed_point.modulus - 1).bit_length() + 7) // 8
            )
        return 4 * self.upload_size


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError("Duplicate YAML keys")
        return mapping


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    )
