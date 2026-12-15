"""E11's two pure pieces: the ground-truth grouping and the purity definition.

Purity has a definition choice that changes the number a lot, so it is pinned
here.  Two of them matter:

* images outside the ground truth get their **own singleton group** rather than
  being ignored -- merging two unrelated library images is a false merge and has
  to cost something;
* singleton *clusters* are excluded by default, because an isolated image is
  trivially pure and would otherwise push the average towards 1 and hide the
  chaining E11 is looking for.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e11_cc import E11_FIELDS, cluster_purity, gt_groups, parse_thresholds


class GtGroupsTest(unittest.TestCase):
    def write(self, payload):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                             encoding="utf-8")
        json.dump(payload, handle)
        handle.close()
        return Path(handle.name)

    def test_query_and_its_positives_share_a_group(self):
        path = self.write({"100": [200, 300]})
        groups = gt_groups(path)
        self.assertEqual(groups[100], groups[200])
        self.assertEqual(groups[100], groups[300])
        path.unlink()

    def test_transitive_closure_across_queries(self):
        """A positive that is also a query links two groups into one."""
        path = self.write({"100": [200], "200": [300]})
        groups = gt_groups(path)
        self.assertEqual(len(set(groups.values())), 1)
        path.unlink()

    def test_separate_groups_stay_separate(self):
        path = self.write({"100": [200], "400": [500]})
        groups = gt_groups(path)
        self.assertEqual(len(set(groups.values())), 2)
        self.assertNotEqual(groups[100], groups[400])
        path.unlink()

    def test_reports_every_member(self):
        path = self.write({"100": [200, 300], "400": [500]})
        self.assertEqual(len(gt_groups(path)), 5)
        path.unlink()


class PurityTest(unittest.TestCase):
    GROUPS = {1: 1, 2: 1, 3: 1, 4: 4, 5: 4}

    def test_a_pure_cluster_scores_one(self):
        labels = [(1, 1), (2, 1), (3, 1)]
        self.assertAlmostEqual(cluster_purity(labels, self.GROUPS)["purity_multi"], 1.0)

    def test_an_outlier_lowers_the_score(self):
        labels = [(1, 1), (2, 1), (3, 1), (99, 1)]     # 99 is its own solo group
        result = cluster_purity(labels, self.GROUPS)
        self.assertAlmostEqual(result["purity_multi"], 3 / 4)

    def test_singleton_clusters_are_excluded_by_default(self):
        labels = [(1, 1), (2, 1), (99, 99)]
        result = cluster_purity(labels, self.GROUPS)
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["multi_clusters"], 1)
        self.assertEqual(result["singleton_clusters"], 1)
        self.assertAlmostEqual(result["purity_multi"], 1.0)
        self.assertAlmostEqual(result["purity_all"], 1.0)

    def test_minimum_size_can_be_turned_off(self):
        labels = [(1, 1), (2, 1), (99, 99)]
        result = cluster_purity(labels, self.GROUPS, minimum_size=1)
        self.assertEqual(result["multi_clusters"], 2)
        self.assertAlmostEqual(result["purity_multi"], 1.0)

    def test_two_groups_in_one_cluster_takes_the_larger(self):
        labels = [(1, 9), (2, 9), (4, 9)]              # 2 from group 1, 1 from group 4
        result = cluster_purity(labels, self.GROUPS)
        self.assertAlmostEqual(result["purity_multi"], 2 / 3)

    def test_an_image_out_of_ground_truth_is_its_own_group(self):
        labels = [(7, 7), (8, 7)]                      # neither is in GROUPS
        result = cluster_purity(labels, self.GROUPS)
        self.assertAlmostEqual(result["purity_multi"], 0.5,
                               "两张都不在真值里，合成一簇纯度只有一半")

    def test_largest_and_counts(self):
        labels = [(1, 1), (2, 1), (3, 1), (4, 4), (5, 4)]
        result = cluster_purity(labels, self.GROUPS)
        self.assertEqual(result["clusters"], 2)
        self.assertEqual(result["largest"], 3)

    def test_empty_input_is_perfectly_pure(self):
        result = cluster_purity([], self.GROUPS)
        self.assertEqual(result["clusters"], 0)
        self.assertEqual(result["purity_multi"], 1.0)


class ThresholdsTest(unittest.TestCase):
    def test_sorts_and_deduplicates(self):
        self.assertEqual(parse_thresholds("0.9,0.75,0.9, 0.8"), [0.75, 0.8, 0.9])

    def test_rejects_an_empty_grid(self):
        with self.assertRaises(SystemExit):
            parse_thresholds(" , ")


class ContractTest(unittest.TestCase):
    def test_threshold_is_part_of_the_merge_key(self):
        self.assertIn("threshold", E11_FIELDS)
        self.assertIn("purity_multi", E11_FIELDS)
        self.assertIn("iterations", E11_FIELDS)


if __name__ == "__main__":
    unittest.main()
