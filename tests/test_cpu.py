import unittest
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.testing import assert_array_equal, assert_allclose

from src.codec import batches, cut, join, encode, decode, quality, HEADER, read_images
from src.vq import Local, nearest, greedy, train_tree, lloyd, initialize


class TestCPU(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(
            256, size=(4, 32, 32, 3), dtype=np.uint8
        )
        self.x = cut(self.rgb)
        self.data = list(batches(self.rgb, 65, 10))

    def test_roundtrip(self):
        assert_array_equal(join(self.x, 32, 32), self.rgb)
        assert_array_equal(self.x[1], self.rgb[0, :4, 4:8].ravel())
        self.assertEqual(len(self.data[-1].x), 61)
        for b in self.data:
            self.assertTrue(b.x.flags.c_contiguous and b.x.dtype == np.float32)
            assert_array_equal(b.x, self.x[(b.image - 10) * 64 + b.position])
        a = self.rgb[:2, :8, :12]
        assert_array_equal(join(cut(a), 8, 12), a)
        with NamedTemporaryFile() as f:
            for img in self.rgb:
                f.write(b"\x08" + img.transpose(2, 0, 1).tobytes())
            f.flush()
            assert_array_equal(read_images(f.name, 1, 3), self.rgb[1:3])

    def test_reference(self):
        c = initialize(self.x, 4, 0)
        dist = np.array(
            [
                [sum((float(a) - b) ** 2 for a, b in zip(row, ctr)) for ctr in c]
                for row in self.x
            ]
        )
        labels = dist.argmin(1)
        assert_array_equal(nearest(self.x, c), labels)
        updated, h = lloyd(Local(self.data), c, 256, 1)
        assert_allclose(
            updated, [self.x[labels == i].mean(0, dtype=float) for i in range(4)]
        )
        self.assertEqual(h[0]["sse"], dist.min(1).sum())
        with self.assertRaises(ArithmeticError):
            lloyd(Local(self.data), c, 255, 1)

    def test_duplicate_empty(self):
        data = list(batches(np.full_like(self.rgb, 7), 17))
        c = np.repeat([[7], [7], [10], [11]], 48, axis=1)
        centers, h = lloyd(Local(data), c, 256, 4, 1e-8)
        assert_array_equal(centers, c)
        self.assertEqual((len(h), h[0]["empty"]), (1, 3))
        tree, trace = train_tree(Local(data), 4, 256, 2)
        assert_array_equal(tree[-1], 7)
        self.assertEqual(trace[-1]["degenerate"], [0, 1])
        ids = greedy(data[0].x, tree)
        assert_array_equal(ids, 0)
        out, _ = decode(encode(ids, tree[-1], (1, 4, 4 * len(ids), 3)))
        assert_array_equal(out, 7)
        with self.assertRaises(ValueError):
            train_tree(Local(data), 3, 256, 1)

    def test_routes(self):
        tree = [np.array([[0.0], [8.0]]), np.array([[0.0], [2.0], [5.0], [10.0]])]
        x = np.array([[1.0], [2.0], [4.0], [5.0], [10.0]])
        assert_array_equal(greedy(x, tree), [0, 1, 1, 2, 3])
        assert_array_equal(nearest(x, tree[-1]), [0, 1, 2, 2, 3])

    def test_bytes(self):
        for k in (256, 257):
            ids = np.arange(256) + k - 256
            centers = np.zeros((k, 48))
            centers[ids] = self.x
            blob = encode(ids, centers, self.rgb.shape)
            self.assertEqual(len(blob), HEADER.size + 192 * k + 256 * (1 + (k > 256)))
            images, stored = decode(blob)
            assert_array_equal(stored, ids)
            self.assertEqual(quality(self.rgb, images), (0, float("inf")))
            for bad in (b"", blob[:-1], blob + b"x", b"BAD!" + blob[4:]):
                with self.assertRaises(ValueError):
                    decode(bad)
        c = np.resize([-1.0, 0.5, 1.5, 256.0], (1, 48))
        blob = encode(np.array([0]), c, (1, 4, 4, 3))
        assert_array_equal(decode(blob)[0].ravel()[:4], [0, 0, 2, 255])
        with self.assertRaises(ValueError):
            decode(blob[:-1] + b"\x01")

    def test_near_constant_and_tie(self):
        images = np.full((2, 4, 4, 3), 250, dtype=np.float32)
        images[1, 0, 0, 0] = 250.01
        x = cut(images)
        assert_array_equal(nearest(x, x), [0, 1])
        tree, trace = train_tree(Local(batches(images, 1)), 2, 2, 1)
        self.assertEqual(trace[0]["degenerate"], [])
        assert_array_equal(tree[0], x)
        tie = np.full((1, 48), 128, dtype=np.float32)
        pair = np.stack((tie[0] - 1, tie[0] + 1))
        assert_array_equal(nearest(tie, pair), [0])
        assert_array_equal(greedy(tie, [pair]), [0])
