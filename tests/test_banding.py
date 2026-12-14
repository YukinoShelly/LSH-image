"""A-2 acceptance: banding keys and multi-probe keys.

The v3.0 contract lists three checks for this task:

1. different ``(band, code)`` pairs must not collide;
2. probing with ``m`` must yield exactly ``b * (1 + m)`` keys, with no repeats;
3. the flipped bits must be the ``m`` bits with the smallest ``|projection|``.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsh.banding import band_keys, minhash_band_keys
from lsh.multiprobe import probe_keys
from lsh.simhash import SimHash, make_hyperplanes, project


class BandKeyTests(unittest.TestCase):
    def test_keys_are_injective_in_the_band_index(self):
        rows = 4
        codes = np.arange(1 << rows)
        seen = set()
        for band in range(8):
            for code in codes:
                key = (band << rows) | int(code)
                self.assertNotIn(key, seen, f"collision at band={band} code={code}")
                seen.add(key)
        self.assertEqual(len(seen), 8 * (1 << rows))

    def test_single_vector_returns_list(self):
        keys = band_keys([0, 1, 2, 3], 8)
        self.assertIsInstance(keys, list)
        self.assertEqual(keys, [0, (1 << 8) | 1, (2 << 8) | 2, (3 << 8) | 3])

    def test_batch_returns_matching_array(self):
        codes = np.array([[1, 2], [3, 4]], dtype=np.int64)
        keys = band_keys(codes, 8)
        self.assertEqual(keys.shape, (2, 2))
        np.testing.assert_array_equal(keys[0], [1, (1 << 8) | 2])

    def test_rejects_out_of_range_codes(self):
        with self.assertRaises(ValueError):
            band_keys([1 << 8], 8)
        with self.assertRaises(ValueError):
            band_keys([-1], 8)
        with self.assertRaises(TypeError):
            band_keys([1.5], 8)
        with self.assertRaises(ValueError):
            band_keys([1], 0)

    def test_minhash_band_keys_are_deterministic_and_distinct(self):
        signature = np.arange(16, dtype=np.int64)
        first = minhash_band_keys(signature, 4)
        second = minhash_band_keys(signature.copy(), 4)
        self.assertEqual(first, second, "分带键必须与进程无关地可复现")
        self.assertEqual(len(first), 4)
        self.assertEqual(len(set(first)), 4)

    def test_minhash_band_keys_reject_bad_input(self):
        with self.assertRaises(ValueError):
            minhash_band_keys(np.arange(10, dtype=np.int64), 4)   # 10 不是 4 的倍数
        with self.assertRaises(ValueError):
            minhash_band_keys(np.array([-1, 0, 1, 2], dtype=np.int64), 4)


class MultiProbeTests(unittest.TestCase):
    def setUp(self):
        self.bands, self.rows = 8, 6
        self.rng = np.random.default_rng(7)
        self.vector = self.rng.standard_normal(12)
        self.hyperplanes = make_hyperplanes(12, self.bands, self.rows, seed=3)
        self.projection = project(self.vector, self.hyperplanes)

    def test_key_count_and_no_duplicates(self):
        for probes in (0, 1, 2):
            keys = probe_keys(self.projection, self.bands, self.rows, probes)
            self.assertEqual(len(keys), self.bands * (1 + probes))
            self.assertEqual(len(set(keys)), len(keys), f"m={probes} 出现重复键")

    def test_flipped_bits_are_the_closest_to_the_hyperplane(self):
        band = 0
        matrix = self.projection.reshape(self.bands, self.rows)
        keys = probe_keys(self.projection, self.bands, self.rows, 2)
        base = keys[0]
        expected_bits = np.argsort(np.abs(matrix[band]), kind="stable")[:2]
        got = {int(base ^ key) for key in keys[1:3]}
        self.assertEqual(got, {1 << int(bit) for bit in expected_bits})

    def test_probe_keys_match_the_simhash_helper(self):
        simhash = SimHash(dim=12, bands=self.bands, rows=self.rows, seed=3)
        self.assertEqual(
            simhash.probe_keys(self.vector, probes=2),
            probe_keys(self.projection, self.bands, self.rows, 2),
        )

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            probe_keys(self.projection, self.bands, self.rows, 7)      # m > R
        with self.assertRaises(ValueError):
            probe_keys(self.projection, self.bands, self.rows, -1)
        with self.assertRaises(ValueError):
            probe_keys(self.projection[:-1], self.bands, self.rows, 1)  # 长度不符
        with self.assertRaises(TypeError):
            probe_keys(self.projection, self.bands, self.rows, 1.0)


if __name__ == "__main__":
    unittest.main()
