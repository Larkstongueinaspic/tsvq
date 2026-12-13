"""Raw 4x4 RGB blocks and a self-contained, byte-aligned image stream."""

import struct
from pathlib import Path

import numpy as np
from .vq import Batch

HEADER = struct.Struct("<4sIHHI")  # magic, number of images, height, width, K


def cut(images):
    n, h, w, c = images.shape
    if h % 4 or w % 4 or c != 3:
        raise ValueError("expected RGB images with sides divisible by four")
    tiles = images.reshape(n, h // 4, 4, w // 4, 4, 3).transpose(0, 1, 3, 2, 4, 5)
    return np.ascontiguousarray(tiles.reshape(-1, 48), dtype=np.float32)


def join(x, h, w):
    tiles = x.reshape(-1, h // 4, w // 4, 4, 4, 3).transpose(0, 1, 3, 2, 4, 5)
    return tiles.reshape(-1, h, w, 3)


def batches(images, size=4096, offset=0):
    if size < 1:
        raise ValueError("invalid batch size")
    x = cut(images)
    per = len(x) // len(images)
    for i in range(0, len(x), size):
        block = x[i : i + size]
        ids = np.arange(i, i + len(block), dtype=np.int32)
        yield Batch(
            block, offset + ids // per, ids % per, np.zeros(len(block), dtype=np.int32)
        )


def read_images(file, start, stop):
    """CIFAR-10 binary records: label followed by three row-major planes."""
    records = np.memmap(file, dtype=np.uint8, mode="r").reshape(-1, 3073)
    if not 0 <= start < stop <= len(records):
        raise ValueError("invalid image range")
    return records[start:stop, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()


def read_stl(file, start, stop):
    """STL-10 raw binary, three column-major 96 x 96 planes, no label byte."""
    images = np.memmap(file, dtype=np.uint8, mode="r").reshape(-1, 3, 96, 96)
    if not 0 <= start < stop <= len(images):
        raise ValueError("invalid image range")
    return images[start:stop].transpose(0, 3, 2, 1).copy()


def image_rdd(sc, file, n, parts, size, reader=read_images):
    path = str(Path(file).resolve())
    spans = [(i, min(i + 64, n)) for i in range(0, n, 64)]

    def load(span):
        a, b = span
        yield from batches(reader(path, a, b), size, a)

    return sc.parallelize(spans, parts).flatMap(load)


def index_type(k):
    if not 1 <= k <= 65536:
        raise ValueError("unsupported codebook size")
    return np.dtype("u1" if k <= 256 else "<u2")


def encode(ids, centers, shape):
    n, h, w, c = shape
    k = len(centers)
    if (
        c != 3
        or min(n, h, w) < 1
        or h % 4
        or w % 4
        or centers.shape != (k, 48)
        or ids.shape != (n * h * w // 16,)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= k
        or not np.isfinite(centers).all()
    ):
        raise ValueError("invalid blocks or indices")
    header = HEADER.pack(b"VQ01", n, h, w, k)
    return (
        header + centers.astype("<f4").tobytes() + ids.astype(index_type(k)).tobytes()
    )


def decode(blob):
    if len(blob) < HEADER.size:
        raise ValueError("truncated stream")
    magic, n, h, w, k = HEADER.unpack_from(blob)
    dt = index_type(k)
    offset = HEADER.size + k * 48 * 4
    if (
        magic != b"VQ01"
        or not min(n, h, w)
        or w % 4
        or h % 4
        or len(blob) != offset + n * h * w // 16 * dt.itemsize
    ):
        raise ValueError("invalid stream")
    centers = np.frombuffer(blob, "<f4", k * 48, HEADER.size).reshape(k, 48)
    ids = np.frombuffer(blob, dt, offset=offset)
    if ids.max() >= k or not np.isfinite(centers).all():
        raise ValueError("invalid codebook or index")
    pixels = np.rint(centers[ids].clip(0, 255)).astype(np.uint8)
    return join(pixels, h, w), ids


def quality(original, decoded):
    if original.shape != decoded.shape:
        raise ValueError("image shapes differ")
    mse = float(np.mean((original.astype(np.float64) - decoded) ** 2))
    return mse, float(10 * np.log10(255**2 / mse)) if mse else float("inf")
