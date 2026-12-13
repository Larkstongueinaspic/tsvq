import unittest
from tempfile import NamedTemporaryFile

import numpy as np
from numpy.testing import assert_array_equal
from src.codec import read_stl, batches, cut, join


class TestSTL(unittest.TestCase):
    def test_column_order_and_tail(self):
        images = np.random.default_rng(42).integers(
            256, size=(9, 96, 96, 3), dtype="u1"
        )
        with NamedTemporaryFile() as f:
            for image in images:
                for channel in range(3):
                    f.write(image[:, :, channel].tobytes(order="F"))
            f.flush()
            loaded = read_stl(f.name, 1, 9)
            assert_array_equal(loaded, images[1:])
            with self.assertRaises(ValueError):
                read_stl(f.name, 0, 10)
        blocks = cut(loaded)
        assert_array_equal(join(blocks, 96, 96), images[1:])
        seq = list(batches(loaded, 4096, offset=1))
        self.assertEqual([len(b.x) for b in seq], [4096, 512])
        for batch in seq:
            assert_array_equal(
                blocks[(batch.image - 1) * 576 + batch.position], batch.x
            )
