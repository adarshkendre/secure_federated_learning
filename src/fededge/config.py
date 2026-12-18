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


class ExperimentConfig(Settings):
    seed: int = Field(ge=0, lt=2**32)
    dataset: Literal["synthetic"]
    partition: Literal["iid"]
    model: Literal["linear"]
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
    aggregation: Literal["plain"]
    weighting: Weighting
    privacy: Literal["none", "gaussian_simulation"]
    resources: Resources | None = None
    compression: Compression | None = None
    noise: Noise | None = None

    @model_validator(mode="after")
    def check_sizes(self) -> Self:
        if not self.cohort_size <= self.clients <= self.train_size:
            raise ValueError("Require cohort_size <= clients <= train_size")
        if self.resources:
            r = self.resources
            if max(r.min_uploads, r.min_recovery) > self.cohort_size:
                raise ValueError("Upload and recovery minima must each fit the cohort")
            if self.weighting != "uniform":
                raise ValueError("Resource experiments require fixed uniform weighting")
        if self.compression:
            if self.weighting != "uniform" or self.compression.k > self.classes * (
                self.features + 1
            ):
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
    def upload_size(self) -> int:
        k = (
            self.compression.k
            if self.compression
            else self.classes * (self.features + 1)
        )
        return k + int(bool(self.noise and self.noise.adaptive))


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
