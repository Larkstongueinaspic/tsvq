import unittest
from unittest.mock import patch

import numpy as np

from src.codec import batches
from src.spark import Spark, context, materialize
from src.vq import Local, train_tree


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
