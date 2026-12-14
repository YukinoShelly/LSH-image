"""Hard gate from handbook section 10: multi-index hashing must be exact.

For every pair with ``d_H <= segments - 1`` at least one of the eight contiguous
8-bit segments has to be identical, so a bucket lookup on all segments can never
miss such a pair. The bit-sampling family is checked against ``1 - d_H / 64``.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsh.mih import (
    BITS,
    DEFAULT_SEGMENTS,
    bit_sampling_collision,
    bucket_keys,
    hamming_distance,
    join_code,
    max_exact_distance,
    split_code,
)

GUARANTEED = DEFAULT_SEGMENTS - 1        # 7 for the handbook's 8 segments


def flip_random_bits(rng, code, count):
    for bit in rng.choice(BITS, size=count, replace=False):
        code ^= 1 << int(bit)
    return code


class MultiIndexRecallTests(unittest.TestCase):
    def test_pigeonhole_recalls_every_pair_within_the_guarantee(self):
        rng = np.random.default_rng(2024)
        self.assertEqual(max_exact_distance(), GUARANTEED)
        for _ in range(2_000):
            left = int(rng.integers(0, 1 << BITS, dtype=np.uint64))
            right = flip_random_bits(rng, left, int(rng.integers(0, GUARANTEED + 1)))
            self.assertLessEqual(hamming_distance(left, right), GUARANTEED)
            shared = set(bucket_keys(left)) & set(bucket_keys(right))
            self.assertTrue(
                shared, f"no shared bucket for d={hamming_distance(left, right)}"
            )

    def test_boundary_distance_breaks_the_guarantee(self):
        code = 0
        flipped = 0
        for segment in range(DEFAULT_SEGMENTS):
            flipped ^= 1 << (segment * 8)      # 每段翻一位 -> 8 段全变
        self.assertEqual(hamming_distance(code, flipped), DEFAULT_SEGMENTS)
        self.assertFalse(set(bucket_keys(code)) & set(bucket_keys(flipped)))

    def test_bit_sampling_collision_probability_matches_theory(self):
        rng = np.random.default_rng(31)
        trials = 2_000
        for distance in (0, 8, 16, 32, 48, 64):
            agreements = 0
            for _ in range(trials):
                left = int(rng.integers(0, 1 << BITS, dtype=np.uint64))
                right = flip_random_bits(rng, left, distance) if distance else left
                self.assertEqual(hamming_distance(left, right), distance)
                bit = int(rng.integers(0, BITS))
                agreements += ((left >> bit) & 1) == ((right >> bit) & 1)
            measured = agreements / trials
            self.assertAlmostEqual(
                measured, bit_sampling_collision(distance), delta=0.03,
                msg=f"d_H={distance}: measured {measured:.3f}, "
                    f"theory {bit_sampling_collision(distance):.3f}",
            )


class MultiIndexKeyTests(unittest.TestCase):
    def test_split_and_join_are_inverse(self):
        rng = np.random.default_rng(7)
        for _ in range(500):
            code = int(rng.integers(0, 1 << BITS, dtype=np.uint64))
            pieces = split_code(code)
            self.assertEqual(len(pieces), DEFAULT_SEGMENTS)
            self.assertTrue(all(0 <= piece < 256 for piece in pieces))
            self.assertEqual(join_code(pieces), code)

    def test_bucket_keys_are_distinct_integers(self):
        rng = np.random.default_rng(9)
        code = int(rng.integers(0, 1 << BITS, dtype=np.uint64))
        keys = bucket_keys(code)
        self.assertEqual(len(keys), DEFAULT_SEGMENTS)
        self.assertEqual(len(set(keys)), DEFAULT_SEGMENTS)
        self.assertTrue(all(isinstance(key, int) for key in keys))

    def test_other_segment_counts(self):
        rng = np.random.default_rng(11)
        for segments in (1, 2, 4, 16, 32, 64):
            code = int(rng.integers(0, 1 << BITS, dtype=np.uint64))
            self.assertEqual(join_code(split_code(code, segments), segments), code)
            self.assertEqual(len(bucket_keys(code, segments)), segments)
            self.assertEqual(max_exact_distance(segments), segments - 1)


class MultiIndexValidationTests(unittest.TestCase):
    def test_rejects_bad_codes(self):
        with self.assertRaises(ValueError):
            split_code(-1)
        with self.assertRaises(ValueError):
            split_code(1 << BITS)
        with self.assertRaises(TypeError):
            split_code(1.5)

    def test_rejects_bad_segments(self):
        with self.assertRaises(ValueError):
            split_code(0, segments=0)
        with self.assertRaises(ValueError):
            split_code(0, segments=7)        # 64 不能被 7 整除
        with self.assertRaises(TypeError):
            split_code(0, segments=8.0)

    def test_rejects_bad_distance(self):
        with self.assertRaises(ValueError):
            bit_sampling_collision(-1)
        with self.assertRaises(ValueError):
            bit_sampling_collision(BITS + 1)
        with self.assertRaises(TypeError):
            bit_sampling_collision(7.0)

    def test_join_rejects_wrong_piece_count(self):
        with self.assertRaises(ValueError):
            join_code((0, 1, 2))
        with self.assertRaises(ValueError):
            join_code((0,) * 7 + (256,))


if __name__ == "__main__":
    unittest.main()
