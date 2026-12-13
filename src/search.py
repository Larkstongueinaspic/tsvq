"""One exact greedy decision per level via precomputed bisectors."""

import numpy as np
from .vq import children


class TreeEncoder:
    """Prepare a fixed balanced tree once, then encode contiguous batches."""

    def __init__(self, levels):
        if not levels:
            raise ValueError("empty tree")
        self.d = levels[0].shape[1]
        self.planes = []
        self.max_center = 0.0
        for depth, raw in enumerate(levels, 1):
            c = np.array(raw, dtype=np.float64, order="C", copy=True)
            if c.shape != (2**depth, self.d) or not np.isfinite(c).all():
                raise ValueError("invalid level")
            self.max_center = max(self.max_center, float(np.max(np.abs(c))))
            left, right = c[::2], c[1::2]
            # d_left^2 - d_right^2 = x @ w - threshold.
            w = 2 * (right - left)
            threshold = np.einsum("ij,ij->i", right - left, right + left)
            self.planes.append((w, threshold, c))

    def encode(self, x):
        x = np.asarray(x, dtype=np.float64, order="C")
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError("invalid feature shape")
        ids = np.zeros(len(x), dtype=np.int32)
        if not len(x):
            return ids
        # Both formulas round. Re-evaluate near a boundary with the reference
        # reduction order. A dot product sums d terms of magnitude O(scale²).
        scale = max(1.0, self.max_center, float(np.max(np.abs(x))))
        guard = 64 * np.finfo(float).eps * self.d**2 * scale**2
        scratch = np.empty_like(x)
        for w, threshold, c in self.planes:
            # ids always in range. mode='clip' avoids take's error-mode buffer.
            np.take(w, ids, axis=0, out=scratch, mode="clip")
            score = np.einsum("ij,ij->i", x, scratch) - threshold[ids]
            nxt = 2 * ids + (score > 0)
            near = np.flatnonzero(abs(score) <= guard)
            if len(near):
                nxt[near] = children(x[near], ids[near], c)
            ids = nxt
        return ids
