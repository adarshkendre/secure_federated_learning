"""Pinned public research datasets. Never deserialize Python dataset pickles."""

import hashlib
import io
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path("data")
SOURCES = {
    "femnist": ("flwrlabs/femnist", "df739a2b09df2b5cc1ec93107659b9a9a8566487", "data"),
    "cifar10": (
        "uoft-cs/cifar10",
        "0b2714987fa478483af9968de7c934580d0bb9a2",
        "plain_text",
    ),
}
HASHES = {
    "femnist": {
        "train": "cdb389c8d41d5facab79a4a8d452724c30d9c629a1c1e0b1e9ae9de2c633522b"
    },
    "cifar10": {
        "train": "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
        "test": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    },
}


def verify(path: Path, digest: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def prepare(dataset: str, download: bool = False) -> None:
    repo, revision, folder = SOURCES[dataset]
    for split, digest in HASHES[dataset].items():
        path = ROOT / dataset / f"{split}.parquet"
        if path.exists():
            verify(path, digest)
            continue
        if not download:
            raise FileNotFoundError(f"Missing {path}. Use --download explicitly.")
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{folder}/{split}-00000-of-00001.parquet"
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with urlopen(url, timeout=180) as source, temp.open("wb") as out:
                shutil.copyfileobj(source, out)
            verify(temp, digest)
            path.hardlink_to(temp)
        finally:
            temp.unlink(missing_ok=True)


@lru_cache(maxsize=2)
def table(dataset: str, split: str, root: Path) -> pa.Table:
    path = root / dataset / f"{split}.parquet"
    verify(path, HASHES[dataset][split])
    fem = dataset == "femnist"
    columns = ["writer_id", "character", "image"] if fem else ["label", "img"]
    data = pq.ParquetFile(path).read(columns=columns, use_threads=False)
    expected = 814277 if fem else (50000 if split == "train" else 10000)
    if len(data) != expected or any(col.null_count for col in data.columns):
        raise ValueError("Unexpected dataset shape or missing values")
    labels = data[columns[-2]].to_numpy()
    if (
        labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= (62 if fem else 10)
    ):
        raise ValueError("Out-of-range image class")
    return data.combine_chunks()


def images(records: list[dict], rgb: bool) -> np.ndarray:
    side = 32 if rgb else 28
    result = np.empty((len(records), 3 if rgb else 1, side, side), dtype=np.uint8)
    for i, record in enumerate(records):
        with Image.open(io.BytesIO(record["bytes"])) as image:
            if image.size != (side, side):
                raise ValueError("Invalid image dimensions")
            pixels = np.asarray(image.convert("RGB" if rgb else "L"))
            result[i] = pixels.transpose(2, 0, 1) if rgb else pixels
    return result


def writer_indices(
    writers: np.ndarray, seed: int, clients: int, train_size: int, public_size: int
) -> list[np.ndarray]:
    """Distinct training writers and disjoint validation and test writer pools."""
    rng = np.random.default_rng([seed, 8])
    if not 0 < clients <= train_size or public_size < 1:
        raise ValueError("Invalid writer sample sizes")
    groups = rng.permutation(np.unique(writers))
    if len(groups) < clients + 2:
        raise ValueError("Insufficient writers for disjoint partitions")
    # Select whole writer identities before sampling rows. Keep one row per client
    # and distribute the remaining sample budget across the selected writers.
    train = groups[:clients]
    valid, test = np.array_split(groups[clients:], 2)

    def pool(group: np.ndarray, n: int) -> np.ndarray:
        rows = np.flatnonzero(np.isin(writers, group))
        if len(rows) < n:
            raise ValueError(
                "Requested sample budget exceeds selected writers' capacity"
            )
        return rng.permutation(rows)[:n]

    candidates = rng.permutation(np.flatnonzero(np.isin(writers, train)))
    if len(candidates) < train_size:
        raise ValueError("Increase client count or decrease FEMNIST train_size")
    _, first = np.unique(writers[candidates], return_index=True)
    selected = np.concatenate(
        [candidates[first], np.delete(candidates, first)[: train_size - clients]]
    )
    shards = [selected[writers[selected] == w] for w in train]
    return [*shards, pool(valid, public_size), pool(test, public_size)]
