"""CPU quantizers. Inputs are RGB blocks, sums and all distances use float64."""

from dataclasses import dataclass
from operator import index
import os

import numpy as np


@dataclass
class Batch:
    x: np.ndarray
    image: np.ndarray
    position: np.ndarray
    node: np.ndarray

    def select(self, index):
        return Batch(
            self.x[index], self.image[index], self.position[index], self.node[index]
        )


def nearest(x, centers):
    x = x.astype(np.float64, copy=False)
    c = np.asarray(centers, dtype=np.float64)
    dist = x @ c.T
    dist *= -2
    dist += np.einsum("ij,ij->i", x, x)[:, None]
    dist += np.einsum("ij,ij->i", c, c)
    np.maximum(dist, 0, out=dist)
    return dist.argmin(axis=1)


def children(x, node, centers):
    left = node * 2

    def cost(ids):
        diff = x - centers[ids].astype(np.float64, copy=False)
        return np.einsum("ij,ij->i", diff, diff)

    return left + (cost(left + 1) < cost(left))


def greedy(x, levels):
    ids = np.zeros(len(x), dtype=np.int32)
    for centers in levels:
        ids = children(x, ids, centers)
    return ids


def route(batch, centers):
    return Batch(
        batch.x, batch.image, batch.position, children(batch.x, batch.node, centers)
    )


@dataclass
class Stats:
    sums: np.ndarray
    counts: np.ndarray
    sse: np.ndarray
    squares: np.ndarray | None
    workers: set

    @classmethod
    def zeros(cls, k, d, moments):
        return cls(
            np.zeros((k, d)),
            np.zeros(k, dtype=np.int64),
            np.zeros(k),
            np.zeros((k, d)) if moments else None,
            {os.getpid()},
        )

    def add(self, other):
        self.sums += other.sums
        self.counts += other.counts
        self.sse += other.sse
        if self.squares is not None:
            self.squares += other.squares
        self.workers.update(other.workers)
        return self

    def means(self, previous):
        n = self.counts[:, None]
        return np.divide(self.sums, n, out=previous.astype(np.float64), where=n > 0)


def partition(batches, centers, mode, parent=None):
    """Emit one additive record even for an empty partition."""
    k, d = centers.shape
    stats = Stats.zeros(k, d, mode == "moments")
    for batch in batches:
        if parent is not None:
            batch = batch.select(batch.node == parent)
        x = batch.x.astype(np.float64, copy=False)
        if not len(x):
            continue
        if mode == "flat":
            ids = nearest(x, centers)
        elif mode == "split":
            ids = children(x, batch.node, centers)
        elif mode == "moments":
            ids = batch.node
            np.add.at(stats.squares, ids, x * x)
        else:
            raise ValueError(mode)
        np.add.at(stats.sums, ids, x)
        stats.counts += np.bincount(ids, minlength=k)
        delta = x - centers[ids]
        stats.sse += np.bincount(ids, np.einsum("ij,ij->i", delta, delta), minlength=k)
    yield stats


def initialize(x, k, seed):
    if not 1 <= k <= len(x):
        raise ValueError("need at least K training blocks")
    ids = np.random.default_rng(seed).choice(len(x), k, replace=False)
    return x[ids].astype(np.float64)


def bisect(stats, parents):
    """Perturb on the largest variance coordinate by half a standard deviation."""
    mean = stats.means(parents)
    var = stats.squares / np.maximum(stats.counts[:, None], 1) - mean**2
    axis = var.argmax(axis=1)
    rows = np.arange(len(mean))
    shift = np.sqrt(np.maximum(0, var[rows, axis])) * 0.5
    pairs = np.repeat(mean, 2, axis=0)
    pairs[2 * rows, axis] -= shift
    pairs[2 * rows + 1, axis] += shift
    return pairs, np.flatnonzero(shift == 0).tolist()


def lloyd(engine, initial, n, rounds, tol=0.0, mode="flat"):
    if rounds < 1 or n <= 0 or tol < 0:
        raise ValueError("invalid training parameters")
    centers = initial.astype(np.float64)
    history = []
    for _ in range(rounds):
        stats = engine.aggregate(centers, mode)
        new = stats.means(centers)
        if stats.counts.sum() != n or not (
            np.isfinite(new).all() and np.isfinite(stats.sse).all()
        ):
            raise ArithmeticError("lost samples or nonfinite values")
        change = float(np.max(np.abs(new - centers)))
        history.append(
            dict(
                count=int(stats.counts.sum()),
                sse=float(stats.sse.sum()),
                empty=int((stats.counts == 0).sum()),
                shift=change,
            )
        )
        centers = new
        if tol and change <= tol:
            break
    return centers, history


def _tree_depth(k):
    k = index(k)
    if k < 2 or k & (k - 1):
        raise ValueError("K must be a power of two >= 2")
    return k.bit_length() - 1


def train_tree(engine, k, n, rounds, tol=0.0, d=48):
    depth = _tree_depth(k)
    levels, history = [], []
    parents = np.zeros((1, d))
    stats = None
    for layer in range(depth):
        if stats is None:
            stats = engine.aggregate(parents, "moments")
        if stats.counts.sum() != n:
            raise ArithmeticError("invalid parent counts")
        initial, degenerate = bisect(stats, parents)
        parents, trace = lloyd(engine, initial, n, rounds, tol, "split")
        levels.append(parents)
        history.append(dict(degenerate=degenerate, iterations=trace))
        if layer + 1 < depth:
            # A routed cache can collect the next layer's moments as it fills.
            stats = engine.advance(parents)
    return levels, history


def train_prefixes(engine, sizes, n, rounds, tol=0.0, d=48):
    """Train once for all requested powers of two under identical settings.

    K only controls when splitting stops. Each smaller tree is a prefix of the
    deepest tree. Treat the shared center arrays and trace entries as read-only.
    """
    depths = {k: _tree_depth(k) for k in sizes}
    if not depths:
        raise ValueError("at least one codebook size is required")
    levels, history = train_tree(engine, max(depths), n, rounds, tol, d)
    return {k: (levels[:depth], history[:depth]) for k, depth in depths.items()}


class Local:
    def __init__(self, batches):
        self.batches = list(batches)

    def aggregate(self, centers, mode, parent=None):
        return next(partition(self.batches, centers, mode, parent))

    def advance(self, centers):
        self.batches = [route(b, centers) for b in self.batches]
