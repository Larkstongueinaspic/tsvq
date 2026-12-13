import unittest
import numpy as np
from numpy.testing import assert_array_equal

from src.search import TreeEncoder
from src.vq import greedy


class TestEncoder(unittest.TestCase):
    def test_equal_and_close(self):
        tree = [np.array([[127.0] * 48, [129.0] * 48])]
        x = np.full((3, 48), 128.0)
        x[1, 0] += 1e-10
        x[2, 0] -= 1e-10
        assert_array_equal(TreeEncoder(tree).encode(x), [0, 1, 0])
        repeated = [np.full((2**depth, 48), 128.0) for depth in range(1, 5)]
        assert_array_equal(TreeEncoder(repeated).encode(x), 0)

    def test_random_levels(self):
        rng = np.random.default_rng(42)
        tree = [
            rng.uniform(0, 255, (2**depth, 48)).astype("f4") for depth in range(1, 11)
        ]
        original = [c.copy() for c in tree]
        enc = TreeEncoder(tree)
        tree[0][:] = 0
        for n in (0, 1, 257, 4096):
            x = rng.integers(256, size=(n, 96), dtype=np.uint8)[:, ::2]
            assert_array_equal(enc.encode(x), greedy(x, original))
        with self.assertRaises(ValueError):
            TreeEncoder(tree[1:])
        with self.assertRaises(ValueError):
            enc.encode(np.ones((10, 20)))


class TestDevicePolicy(unittest.TestCase):
    def test_idle_only(self):
        from unittest.mock import patch
        from src.device import idle_devices

        table = "0, A, 0, 0\n1, B, 0, 1\n2, C, 20, 0\n3, D, 0, 0\n4, E, 0, 0"
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0,1,2,D"}):
            with patch(
                "src.device.subprocess.check_output", side_effect=[table, "A\n"]
            ):
                self.assertEqual(list(idle_devices()), [("3", "D")])
