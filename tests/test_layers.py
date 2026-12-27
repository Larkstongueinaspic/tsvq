import unittest
from unittest.mock import patch

import numpy as np

from src.codec import batches
from src.spark import Spark, context, materialize
from src.vq import Local, train_prefixes, train_tree


class TestPrefixes(unittest.TestCase):
    def test_unsorted_sizes_and_early_stopping(self):
        rng = np.random.default_rng(12)
        images = rng.integers(256, size=(2, 8, 8, 3), dtype=np.uint8)
        data = list(batches(images, 3))
        models = train_prefixes(Local(data), [8, 2, 4, 2], 8, 5, tol=1e-6)
        self.assertEqual(set(models), {2, 4, 8})
        for k, (levels, history) in models.items():
            expected, trace = train_tree(Local(data), k, 8, 5, tol=1e-6)
            self.assertEqual(history, trace)
            self.assertIs(levels[-1], models[8][0][len(levels) - 1])
            for left, right in zip(levels, expected, strict=True):
                np.testing.assert_array_equal(left, right)

    def test_reject_invalid_size_before_training(self):
        engine = Local([])
        for sizes in ([], [1, 8], [8, 3]):
            with self.assertRaises(ValueError):
                train_prefixes(engine, sizes, 10, 2)


class TestLayerCache(unittest.TestCase):
    def test_fused_training_and_lineage_replay(self):
        images = np.random.default_rng(23).integers(
            256, size=(4, 32, 32, 3), dtype=np.uint8
        )
        data = list(batches(images, 100))
        reference, _ = train_tree(Local(data), 8, 256, 2)
        with context(2) as sc:
            base = materialize(sc.parallelize(data, 4))
            with Spark(base, fuse_moments=True) as engine:
                sc.setJobGroup("fused", "three levels, two iterations")
                levels, _ = train_tree(engine, 8, 256, 2)
                jobs = sc.statusTracker().getJobIdsForGroup("fused")
                self.assertEqual(len(jobs), 9)
                for expected, actual in zip(reference, levels, strict=True):
                    np.testing.assert_array_equal(actual, expected)

                # Recompute both routed ancestors after eviction.
                routed = engine.current
                before = engine.aggregate(levels[-2], "moments")
                routed.unpersist(blocking=True)
                after = engine.aggregate(levels[-2], "moments")
                np.testing.assert_array_equal(after.counts, before.counts)
                np.testing.assert_array_equal(after.squares, before.squares)
            self.assertTrue(base.is_cached)
            base.unpersist()

    def test_failed_transition_keeps_previous_layer(self):
        data = list(batches(np.full((1, 4, 4, 3), 9, dtype=np.uint8)))
        with context(1) as sc:
            base = materialize(sc.parallelize(data, 2))
            with Spark(base, fuse_moments=True) as engine:
                pair = np.full((2, 48), 9.0)
                engine.advance(pair)
                previous = engine.current
                with patch.object(engine, "_reduce", side_effect=RuntimeError) as fail:
                    with self.assertRaises(RuntimeError):
                        engine.advance(np.full((4, 48), 9.0))
                self.assertFalse(fail.call_args.args[0].is_cached)
                self.assertIs(engine.current, previous)
                self.assertTrue(previous.is_cached)
                self.assertEqual(len(engine.routing), 1)
                stats = engine.advance(np.full((4, 48), 9.0))
                np.testing.assert_array_equal(stats.counts, [1, 0, 0, 0])
                self.assertFalse(previous.is_cached)
            self.assertFalse(engine.current.is_cached)
            self.assertTrue(base.is_cached)
            base.unpersist()
