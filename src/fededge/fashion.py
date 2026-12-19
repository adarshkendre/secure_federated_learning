"""Explicit, checksum-verified Fashion-MNIST acquisition and IDX decoding."""

import gzip
import hashlib
import struct
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path("data/FashionMNIST/raw")
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FILES = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def verify(blob: bytes, name: str) -> None:
    if hashlib.md5(blob, usedforsecurity=False).hexdigest() != FILES[name]:
        raise ValueError(f"Fashion-MNIST checksum mismatch for {name}")


def prepare(download: bool = False) -> None:
    for name in FILES:
        path = ROOT / name
        if path.is_file():
            verify(path.read_bytes(), name)
        elif download:
            ROOT.mkdir(parents=True, exist_ok=True)
            with urlopen(SOURCE + name, timeout=120) as response:
                blob = response.read(32 * 1024 * 1024)
            verify(blob, name)
            with path.open("xb") as out:
                out.write(blob)
        else:
            raise FileNotFoundError(
                f"Missing {path}. Use --download to fetch Fashion-MNIST explicitly."
            )


def decode(blob: bytes, count: int, images: bool) -> np.ndarray:
    header = (
        struct.pack(">IIII", 2051, count, 28, 28)
        if images
        else struct.pack(">II", 2049, count)
    )
    raw = gzip.decompress(blob)
    shape = (count, 1, 28, 28) if images else (count,)
    if not raw.startswith(header) or len(raw) != len(header) + int(np.prod(shape)):
        raise ValueError("Invalid Fashion-MNIST IDX header or length")
    values = np.frombuffer(raw, dtype=np.uint8, offset=len(header)).reshape(shape)
    if not images and (values > 9).any():
        raise ValueError("Invalid Fashion-MNIST label")
    return values


@lru_cache(maxsize=1)
def load_arrays(root: Path) -> tuple[np.ndarray, ...]:
    arrays = []
    for name in FILES:
        blob = (root / name).read_bytes()
        verify(blob, name)
        arrays.append(
            decode(blob, 60000 if name.startswith("train") else 10000, "images" in name)
        )
    return tuple(arrays)
