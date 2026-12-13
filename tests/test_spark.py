import unittest

import numpy as np
from numpy.testing import assert_array_equal, assert_allclose
from src.spark import Spark, context, materialize
from src.vq import Local, train_tree, greedy, initialize, lloyd, nearest
from src.codec import batches, cut


class TestSpark(unittest.TestCase):
    def test_synthetic(self):
        rgb = np.random.default_rng(42).integers(
            256, size=(4, 32, 32, 3), dtype=np.uint8
        )
        x = cut(rgb)
        data = list(batches(rgb, 100))
        init = initialize(x, 4, 42)
        ref, trace = lloyd(Local(data), init, 256, 4)
        one, _ = lloyd(Local(data), init, 256, 1)
        tree, history = train_tree(Local(data), 4, 256, 4)
        leaf = tree[-1]

        def loss(ids):
            return float(((x - leaf[ids]) ** 2).sum())

        full, fast = loss(nearest(x, leaf)), loss(greedy(x, tree))
        self.assertLessEqual(full, fast + 1e-6)
        print(f"seed=42, K=4, blocks=256, rounds=4, full={full}, greedy={fast}")
        print("flat reference:", trace)
        print("tree reference:", history)
        with context(2) as sc:
            for p in (2, 4):
                base = materialize(sc.parallelize(data, p))
                with Spark(base) as engine:
                    first, _ = lloyd(engine, init, 256, 1)
                    actual, log = lloyd(engine, init, 256, 4)
                    built, records = train_tree(engine, 4, 256, 4)
                    for a, b in [(first, one), (actual, ref), *zip(tree, built)]:
                        assert_allclose(a, b, rtol=0, atol=1e-10)
                    assert_array_equal(greedy(x, tree), greedy(x, built))
                    errors = []
                    for left, right in [(log, trace)] + [
                        (r["iterations"], h["iterations"])
                        for r, h in zip(records, history)
                    ]:
                        for a, b in zip(left, right, strict=True):
                            self.assertEqual(a["count"], 256)
                            self.assertEqual(a["empty"], b["empty"])
                            errors.append(abs(a["sse"] - b["sse"]))
                    self.assertLessEqual(max(errors), 1e-6)
                    print(
                        f"parts={p} workers={len(engine.workers)} first_max={abs(first - one).max()} flat_max={abs(actual - ref).max()} tree_max={max(abs(a - b).max() for a, b in zip(tree, built))} sse_max={max(errors)}"
                    )
                base.unpersist()
            pure = list(batches(np.zeros_like(rgb)))
            with Spark(sc.parallelize(pure, 4)) as engine:
                built, records = train_tree(engine, 4, 256, 1)
                self.assertEqual(records[-1]["degenerate"], [0, 1])
                assert_array_equal(built[-1], 0)
            images = np.full((3, 4, 4, 3), 250, dtype=np.float32)
            images[1, 0, 0, 0] = 250.01
            images[2] = 128
            c = np.vstack(
                (cut(images[:2]), np.full((1, 48), 127), np.full((1, 48), 129))
            )
            with Spark(sc.parallelize(list(batches(images, 1)), 4)) as engine:
                stats = engine.aggregate(c, "flat")
                assert_array_equal(stats.counts, [1, 1, 1, 0])
                assert_array_equal(stats.sse, [0, 0, 48, 0])
                assert_array_equal(stats.means(c)[3], c[3])
