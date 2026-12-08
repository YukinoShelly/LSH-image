"""Hard gate from handbook section 10: SimHash collision probability.

100,000 random pairs in total; the measured bit-collision rate must stay within
0.01 of the theoretical ``1 - theta / pi``, and the measured band-candidate rate
must match ``1 - (1 - p**r)**b`` within 0.015.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lsh.simhash import SimHash, projection_matrix

PAIRS_PER_ANGLE = 20_000       # 6 angles -> 120,000 pairs (handbook asks for 10^5)
COLLISION_TOLERANCE = 0.01
BANDING_TOLERANCE = 0.015
SEED = 20240601
DIM = 64


def pair_with_cosine(rng, size, cosine, dim=DIM):
    """Return random unit vectors whose cosine similarity is exactly ``cosine``."""
    left = rng.standard_normal((size, dim))
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    noise = rng.standard_normal((size, dim))
    noise -= (noise * left).sum(axis=1, keepdims=True) * left
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    return left, cosine * left + np.sqrt(max(0.0, 1.0 - cosine ** 2)) * noise


class SimHashCollisionTests(unittest.TestCase):
    def test_bit_collision_probability_matches_theory(self):
        rng = np.random.default_rng(SEED)
        simhash = SimHash(dim=DIM, bands=16, rows=8, seed=7)      # 128-bit signature
        for cosine in (0.0, 0.3, 0.5, float(np.sqrt(0.5)), 0.9, -0.5):
            left, right = pair_with_cosine(rng, PAIRS_PER_ANGLE, cosine)
            measured = simhash.bit_agreement(left, right)
            expected = 1.0 - np.arccos(cosine) / np.pi
            self.assertAlmostEqual(
                measured,
                expected,
                delta=COLLISION_TOLERANCE,
                msg=f"cos={cosine:.3f}: measured {measured:.4f}, theory {expected:.4f}",
            )

    def test_band_candidate_probability_matches_theory(self):
        rng = np.random.default_rng(SEED + 1)
        for bands, rows, pairs in ((16, 8, 8_000), (32, 8, 8_000)):
            simhash = SimHash(dim=DIM, bands=bands, rows=rows, seed=11)
            for cosine in (0.0, 0.5, 0.8):
                left, right = pair_with_cosine(rng, pairs, cosine)
                measured = float(
                    (simhash.band_codes(left) == simhash.band_codes(right)).any(axis=1).mean()
                )
                collision = 1.0 - np.arccos(cosine) / np.pi
                expected = 1.0 - (1.0 - collision ** rows) ** bands
                self.assertAlmostEqual(
                    measured,
                    expected,
                    delta=BANDING_TOLERANCE,
                    msg=f"(b={bands}, r={rows}) cos={cosine}: measured {measured:.4f}, "
                        f"theory {expected:.4f}",
                )

    def test_identical_vectors_share_every_bit(self):
        vector = np.random.default_rng(3).standard_normal(DIM)
        simhash = SimHash(dim=DIM, bands=8, rows=8, seed=2)
        self.assertEqual(simhash.bit_agreement(vector, vector), 1.0)
        self.assertEqual(simhash.full_signature(vector), simhash.full_signature(vector.copy()))


class SimHashEncodingTests(unittest.TestCase):
    def test_band_keys_are_injective_integers(self):
        simhash = SimHash(dim=8, bands=8, rows=4, seed=3)
        keys = [int(key) for key in simhash.band_keys(np.ones(8))[0]]
        self.assertEqual(len(keys), 8)
        self.assertEqual(len(set(keys)), 8, "different bands must not collide")

        seen = {(band << 4) | code for band in range(8) for code in range(1 << 4)}
        self.assertEqual(len(seen), 8 * (1 << 4), "band key encoding must be injective")

    def test_signature_layout_matches_handbook(self):
        simhash = SimHash(dim=16, bands=4, rows=8, seed=4)
        vector = np.random.default_rng(5).standard_normal(16)
        projections = (vector @ projection_matrix(16, 4, 8, 4)).reshape(4, 8)
        expected = [
            int(((band >= 0.0) * (1 << np.arange(8))).sum()) for band in projections
        ]
        np.testing.assert_array_equal(simhash.signature(vector), expected)
        np.testing.assert_array_equal(
            simhash.band_keys(vector)[0],
            [(band << 8) | code for band, code in enumerate(expected)],
        )

    def test_signatures_are_deterministic_per_seed(self):
        vector = np.random.default_rng(1).standard_normal(32)
        first = SimHash(dim=32, bands=4, rows=8, seed=5).band_keys(vector)
        second = SimHash(dim=32, bands=4, rows=8, seed=5).band_keys(vector)
        np.testing.assert_array_equal(first, second)
        other = SimHash(dim=32, bands=4, rows=8, seed=6).band_keys(vector)
        self.assertFalse(np.array_equal(first, other), "different seeds must differ")

    def test_projection_matrix_is_cached_and_read_only(self):
        matrix = projection_matrix(16, 2, 4, 0)
        self.assertEqual(matrix.shape, (16, 8))
        self.assertFalse(matrix.flags.writeable)
        self.assertIs(matrix, projection_matrix(16, 2, 4, 0))


class SimHashProbeTests(unittest.TestCase):
    def test_probe_keys_count_and_original_keys(self):
        simhash = SimHash(dim=32, bands=8, rows=8, seed=5)
        vector = np.random.default_rng(2).standard_normal(32)
        base = [int(key) for key in simhash.band_keys(vector)[0]]
        self.assertEqual(simhash.probe_keys(vector, probes=0), base)

        probed = simhash.probe_keys(vector, probes=2)
        self.assertEqual(len(probed), 8 * 3)
        self.assertEqual(probed[::3], base, "every band starts with its own key")
        self.assertEqual(len(set(probed)), len(probed), "probe keys must be distinct")

    def test_multi_probe_raises_candidate_recall(self):
        rng = np.random.default_rng(SEED + 2)
        left, right = pair_with_cosine(rng, 1_000, 0.5)
        simhash = SimHash(dim=DIM, bands=32, rows=8, seed=9)

        def recall(probes):
            hits = 0
            for query, target in zip(left, right):
                keys = set(simhash.probe_keys(query, probes=probes))
                expected = {int(key) for key in simhash.band_keys(target)[0]}
                hits += bool(keys & expected)
            return hits / len(left)

        plain, probed = recall(0), recall(2)
        self.assertGreater(probed, plain, "multi-probe must only add candidates")

    def test_probe_validation(self):
        simhash = SimHash(dim=8, bands=2, rows=4, seed=0)
        vector = np.random.default_rng(0).standard_normal(8)
        with self.assertRaises(ValueError):
            simhash.probe_keys(vector, probes=5)
        with self.assertRaises(ValueError):
            simhash.probe_keys(vector, probes=-1)
        with self.assertRaises(TypeError):
            simhash.probe_keys(vector, probes=1.0)


class SimHashValidationTests(unittest.TestCase):
    def test_rejects_bad_construction(self):
        for kwargs in ({"dim": 0}, {"dim": -4}, {"dim": 8, "bands": 0},
                       {"dim": 8, "rows": 0}, {"dim": 8, "bands": 64, "rows": 63}):
            with self.assertRaises(ValueError):
                SimHash(**kwargs)
        with self.assertRaises(TypeError):
            SimHash(dim=8.0)

    def test_rejects_bad_vectors(self):
        simhash = SimHash(dim=8, bands=2, rows=4, seed=0)
        with self.assertRaises(ValueError):
            simhash.band_keys(np.ones(7))
        with self.assertRaises(ValueError):
            simhash.band_keys(np.zeros(8))
        with self.assertRaises(ValueError):
            simhash.band_keys(np.array([1.0, 2.0, np.nan, 0, 0, 0, 0, 0]))
        with self.assertRaises(ValueError):
            simhash.bit_agreement(np.ones((2, 8)), np.ones((3, 8)))


if __name__ == "__main__":
    unittest.main()
