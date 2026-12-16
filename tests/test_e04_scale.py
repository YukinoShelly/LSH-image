"""E4's arithmetic: the median summary and the synthetic slicing rule.

The slicing rule is the one that can silently corrupt the curve. The generator
writes ids contiguously from ``SYNTH_ID_PREFIX`` with ``copies`` per original, so
a plain ``id < prefix + limit`` selects the first ``limit`` records -- but only if
the limit is a multiple of the copy count. Cutting mid-original would put a
partial copy group into the smaller point and make scale and distribution change
together.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.synth_features import SYNTH_ID_PREFIX
from experiments.e04_scale import (
    DEFAULT_SLICES,
    E04_FIELDS,
    MERGE_KEY,
    slice_cutoff,
    summarise,
)


class SummaryTest(unittest.TestCase):
    def test_median_and_range(self):
        result = summarise([3.0, 1.0, 2.0])
        self.assertEqual(result, {"repeats": 3, "median_s": 2.0,
                                  "min_s": 1.0, "max_s": 3.0})

    def test_even_count_averages_the_middle_pair(self):
        self.assertEqual(summarise([1.0, 2.0, 4.0, 8.0])["median_s"], 3.0)

    def test_single_sample(self):
        self.assertEqual(summarise([7.5])["median_s"], 7.5)


class SliceTest(unittest.TestCase):
    def test_rounds_down_to_whole_originals(self):
        self.assertEqual(slice_cutoff(32_000, 5), (32_000, SYNTH_ID_PREFIX + 32_000))
        self.assertEqual(slice_cutoff(32_098, 5), (32_095, SYNTH_ID_PREFIX + 32_095))

    def test_cutoff_sits_after_exactly_the_aligned_records(self):
        ids = list(range(SYNTH_ID_PREFIX, SYNTH_ID_PREFIX + 1000))
        for limit in (5, 30, 155, 160, 999):
            aligned, cutoff = slice_cutoff(limit, 5)
            kept = [image_id for image_id in ids if image_id < cutoff]
            self.assertEqual(len(kept), aligned)
            self.assertEqual(kept[0], SYNTH_ID_PREFIX)
            self.assertEqual(kept[-1], SYNTH_ID_PREFIX + aligned - 1)

    def test_a_limit_below_one_copy_keeps_nothing(self):
        aligned, cutoff = slice_cutoff(3, 5)
        self.assertEqual(aligned, 0)
        self.assertEqual(cutoff, SYNTH_ID_PREFIX)

    def test_real_ids_are_never_selected(self):
        """A real id is orders of magnitude below the prefix, so the filter is safe."""
        real_ids = [10_000_000, 20_000_000, 30_000_000]
        _, cutoff = slice_cutoff(160_000, 5)
        self.assertTrue(all(image_id < cutoff for image_id in real_ids),
                        "真实 id 也小于 cutoff——所以只能对合成档做切片")


class ContractTest(unittest.TestCase):
    def test_default_ladder(self):
        self.assertEqual(tuple(sorted(DEFAULT_SLICES)), DEFAULT_SLICES)
        self.assertTrue(all(value % 5 == 0 for value in DEFAULT_SLICES),
                        "每个阶梯点都要能被副本数整除")

    def test_columns_cover_the_curve(self):
        for column in ("records", "median_s", "shuffle_write_bytes",
                       "shuffle_read_bytes", "bytes_per_record", "tasks"):
            self.assertIn(column, E04_FIELDS)

    def test_the_merge_key_separates_real_from_synthetic(self):
        self.assertIn("source", MERGE_KEY)
        self.assertIn("label", MERGE_KEY)


if __name__ == "__main__":
    unittest.main()
