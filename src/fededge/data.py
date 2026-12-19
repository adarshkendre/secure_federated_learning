from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import torch
from torch import Tensor

from . import fashion, vision
from .config import ExperimentConfig


@dataclass(frozen=True)
class Partition:
    x: Tensor
    y: Tensor
    ids: tuple[int, ...]


def partition_ids(
    train: np.ndarray, labels: np.ndarray, cfg: ExperimentConfig
) -> list[np.ndarray]:
    if cfg.partition == "iid":
        return list(np.array_split(train, cfg.clients))
    rng = np.random.default_rng([cfg.seed, 7])
    groups: list[list[int]] = [[] for _ in range(cfg.clients)]
    for label in range(cfg.classes):
        ids = train[labels[train] == label]
        weights = rng.dirichlet(np.full(cfg.clients, cfg.alpha))
        sizes = rng.multinomial(len(ids), weights)
        for group, part in zip(
            groups, np.split(ids, np.cumsum(sizes)[:-1]), strict=True
        ):
            group.extend(part.tolist())
    # Extreme skew can leave clients empty. Transfer one random example from
    # the largest shard, keeping every example and avoiding resampling bias.
    for group in groups:
        if not group:
            donor = max(groups, key=len)
            group.append(donor.pop(int(rng.integers(len(donor)))))
    return [rng.permutation(group) for group in groups]


def image_partition(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> Partition:
    images = torch.from_numpy(x[ids]).float().div_(255)
    return Partition(
        images, torch.from_numpy(y[ids].astype(np.int64)), tuple(ids.tolist())
    )


def test_data(cfg: ExperimentConfig) -> Partition:
    if cfg.dataset in vision.SOURCES:
        data = vision.table(
            cfg.dataset,
            "train" if cfg.dataset == "femnist" else "test",
            vision.ROOT.resolve(),
        )
        ids = (
            writer_splits(cfg, data)[-1]
            if cfg.dataset == "femnist"
            else np.arange(len(data))
        )
        return parquet_partition(data, ids, cfg.dataset == "cifar10")
    _, _, x, y = fashion.load_arrays(fashion.ROOT.resolve())
    return image_partition(x, y, np.arange(len(y)))


def writer_splits(cfg: ExperimentConfig, data: pa.Table) -> list[np.ndarray]:
    writers = data["writer_id"].combine_chunks().dictionary_encode().indices.to_numpy()
    return vision.writer_indices(
        writers, cfg.seed, cfg.clients, cfg.train_size, cfg.public_size
    )


def parquet_partition(data: pa.Table, ids: np.ndarray, rgb: bool) -> Partition:
    selected = data.take(ids)
    x = vision.images(selected["img" if rgb else "image"].to_pylist(), rgb)
    y = selected["label" if rgb else "character"].to_numpy().astype(np.int64)
    return Partition(
        torch.from_numpy(x).float().div_(255), torch.from_numpy(y), tuple(ids.tolist())
    )


def make_data(cfg: ExperimentConfig) -> tuple[list[Partition], Partition]:
    rng = np.random.default_rng([cfg.seed, 1])
    n = cfg.train_size + cfg.public_size
    if cfg.dataset in vision.SOURCES:
        data = vision.table(cfg.dataset, "train", vision.ROOT.resolve())
        rgb = cfg.dataset == "cifar10"
        if rgb:
            if n > len(data):
                raise ValueError("Requested more images than available")
            order = rng.permutation(len(data))[:n]
            shards = partition_ids(
                order[: cfg.train_size], data["label"].to_numpy(), cfg
            )
            public = order[cfg.train_size :]
        else:
            *shards, public, _ = writer_splits(cfg, data)
        return [parquet_partition(data, s, rgb) for s in shards], parquet_partition(
            data, public, rgb
        )
    if cfg.dataset == "fashion_mnist":
        x, y, _, _ = fashion.load_arrays(fashion.ROOT.resolve())
        if n > len(y):
            raise ValueError("Requested more images than available")
        order = rng.permutation(len(y))[:n]
        shards = partition_ids(order[: cfg.train_size], y, cfg)
        return [image_partition(x, y, s) for s in shards], image_partition(
            x, y, order[cfg.train_size :]
        )
    x = rng.standard_normal((n, cfg.features), dtype=np.float32)
    teacher = rng.standard_normal((cfg.features, cfg.classes), dtype=np.float32)
    y = (x @ teacher).argmax(axis=1).astype(np.int64)
    order = rng.permutation(n)

    def take(indices: np.ndarray) -> Partition:
        return Partition(
            torch.from_numpy(x[indices]),
            torch.from_numpy(y[indices]),
            tuple(indices.tolist()),
        )

    shards = partition_ids(order[: cfg.train_size], y, cfg)
    return [take(s) for s in shards], take(order[cfg.train_size :])
