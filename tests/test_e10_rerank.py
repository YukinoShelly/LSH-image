"""E10's pure parts: the timing summary, the two-mode agreement, the crossover.

The Spark part of E10 is two ``query_batch`` calls per repeat, and both rerank
modes are already checked against each other on a real local Spark context in
``tests/test_pipeline_local.py::test_both_rerank_modes_agree``.  What is new here
is the bookkeeping that turns those runs into an answer, so that is what gets
tested without a cluster.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prep.synth_features import SYNTH_ID_PREFIX
from experiments.e10_rerank_mode import (
    DEFAULT_QUERIES,
    DEFAULT_TOPK,
    E10_FIELDS,
    MODES,
    aggregate_costs,
    compare_rankings,
    crossover_summary,
    parse_args,
    pick_query_ids,
    summarise,
)


def query_row(qid, ids, scores):
    return {"qid": int(qid), "topk_ids": list(ids), "topk_scores": list(scores),
            "cand_count": len(ids)}


def point_row(label, rerank, median_s, records=32_098, source="real"):
    return {"exp": "e10", "source": source, "label": label, "algo": "simhash",
            "records": records, "rerank": rerank, "median_s": median_s}


class SummariseTest(unittest.TestCase):
    def test_median_min_max_of_three_samples(self):
        summary = summarise([4.0, 2.0, 3.0])
        self.assertEqual(summary, {"repeats": 3, "median_s": 3.0, "min_s": 2.0, "max_s": 4.0})

    def test_two_samples_use_the_midpoint_like_statistics_median(self):
        self.assertEqual(summarise([2.0, 4.0])["median_s"], 3.0)

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            summarise([])


class QueryIdTest(unittest.TestCase):
    def test_ids_are_strided_not_consecutive(self):
        ids = pick_query_ids(SYNTH_ID_PREFIX, 32_000, 8)
        self.assertEqual(len(ids), 8)
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(set(ids)), 8)
        gaps = {right - left for left, right in zip(ids, ids[1:])}
        self.assertEqual(len(gaps), 1, "应当使用等距抽样")
        self.assertGreater(gaps.pop(), 1,
                           "连续 id 是同一原图的副本，不能当查询抽样")

    def test_ids_stay_inside_the_slice(self):
        records = 6_400
        for image_id in pick_query_ids(SYNTH_ID_PREFIX, records, 20):
            self.assertGreaterEqual(image_id, SYNTH_ID_PREFIX)
            self.assertLess(image_id, SYNTH_ID_PREFIX + records)

    def test_count_larger_than_the_slice_is_clamped(self):
        ids = pick_query_ids(SYNTH_ID_PREFIX, 5, 12)
        self.assertLessEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), len(ids))

    def test_bad_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            pick_query_ids(SYNTH_ID_PREFIX, 0, 4)
        with self.assertRaises(ValueError):
            pick_query_ids(SYNTH_ID_PREFIX, 100, 0)


class AgreementTest(unittest.TestCase):
    def test_identical_rankings(self):
        broadcast = [query_row(10, [1, 2, 3], [0.9, 0.5, 0.4])]
        join = [query_row(10, [1, 2, 3], [0.9, 0.5, 0.4])]
        result = compare_rankings(broadcast, join)
        self.assertTrue(result["identical_topk"])
        self.assertEqual(result["mismatched_queries"], 0)
        self.assertEqual(result["max_score_delta"], 0.0)

    def test_float_noise_in_scores_is_reported_without_failing_the_ranking(self):
        broadcast = [query_row(10, [1, 2], [0.9, 0.5])]
        join = [query_row(10, [1, 2], [0.9 - 1e-7, 0.5 + 2e-7])]
        result = compare_rankings(broadcast, join)
        self.assertTrue(result["identical_topk"])
        self.assertAlmostEqual(result["max_score_delta"], 2e-7, places=10)

    def test_a_swapped_pair_is_counted(self):
        broadcast = [query_row(10, [1, 2, 3], [0.9, 0.5, 0.4]),
                     query_row(11, [4, 5], [0.7, 0.6])]
        join = [query_row(10, [1, 3, 2], [0.9, 0.5, 0.4]),
                query_row(11, [4, 5], [0.7, 0.6])]
        result = compare_rankings(broadcast, join)
        self.assertFalse(result["identical_topk"])
        self.assertEqual(result["mismatched_queries"], 1)
        self.assertEqual(result["min_topk_overlap"], 1.0, "同一批候选只是换位")
        self.assertEqual(result["max_rank_shift"], 1)

    def test_a_replaced_candidate_lowers_the_overlap(self):
        broadcast = [query_row(10, [1, 2, 3, 4], [0.9, 0.5, 0.4, 0.3])]
        join = [query_row(10, [1, 2, 3, 9], [0.9, 0.5, 0.4, 0.3])]
        result = compare_rankings(broadcast, join)
        self.assertEqual(result["min_topk_overlap"], 0.75)
        self.assertEqual(result["max_rank_shift"], 0)
        self.assertEqual(result["max_score_delta"], 0.0)

    def test_the_worst_query_decides_the_overlap(self):
        broadcast = [query_row(10, [1, 2], [0.9, 0.5]), query_row(11, [3, 4], [0.9, 0.5])]
        join = [query_row(10, [1, 2], [0.9, 0.5]), query_row(11, [3, 9], [0.9, 0.5])]
        self.assertEqual(compare_rankings(broadcast, join)["min_topk_overlap"], 0.5)

    def test_different_query_sets_are_an_error_not_a_silent_pass(self):
        with self.assertRaises(ValueError):
            compare_rankings([query_row(10, [1], [0.5])], [query_row(11, [1], [0.5])])

    def test_only_shared_hits_contribute_to_the_score_delta(self):
        broadcast = [query_row(10, [1, 2], [0.9, 0.5])]
        join = [query_row(10, [1, 3], [0.9, 0.4])]
        result = compare_rankings(broadcast, join)
        self.assertEqual(result["max_score_delta"], 0.0)
        self.assertFalse(result["identical_topk"])


class CrossoverTest(unittest.TestCase):
    def test_broadcast_wins_everywhere_in_range(self):
        rows = [
            point_row("S-real", "broadcast", 8.0, 32_098),
            point_row("S-real", "join", 20.0, 32_098),
            point_row("synth-64k", "broadcast", 15.0, 64_000, source="synth"),
            point_row("synth-64k", "join", 30.0, 64_000, source="synth"),
        ]
        summary = crossover_summary(rows)
        self.assertFalse(summary["join_wins_in_range"])
        self.assertIsNone(summary["first_join_win"])
        self.assertEqual([point["winner"] for point in summary["points"]],
                         ["broadcast", "broadcast"])
        self.assertEqual([point["ratio"] for point in summary["points"]], [0.4, 0.5])

    def test_the_first_size_where_join_wins_is_the_crossing_point(self):
        rows = [
            point_row("S-real", "broadcast", 8.0, 32_098),
            point_row("S-real", "join", 20.0, 32_098),
            point_row("synth-64k", "broadcast", 15.0, 64_000, source="synth"),
            point_row("synth-64k", "join", 25.0, 64_000, source="synth"),
            point_row("synth-160k", "broadcast", 90.0, 160_000, source="synth"),
            point_row("synth-160k", "join", 45.0, 160_000, source="synth"),
        ]
        summary = crossover_summary(rows)
        self.assertTrue(summary["join_wins_in_range"])
        crossing = summary["first_join_win"]
        self.assertEqual(crossing["label"], "synth-160k")
        self.assertEqual(crossing["records"], 160_000)
        self.assertEqual(crossing["ratio"], 2.0)
        self.assertEqual([point["records"] for point in summary["points"]],
                         [32_098, 64_000, 160_000], "点必须按记录数排序")

    def test_points_missing_one_mode_are_skipped(self):
        rows = [point_row("S-real", "broadcast", 8.0),
                point_row("S-real", "join", 20.0),
                point_row("synth-32k", "broadcast", 5.0, 32_000, source="synth")]
        summary = crossover_summary(rows)
        self.assertEqual([point["label"] for point in summary["points"]], ["S-real"])

    def test_a_zero_join_time_does_not_divide_by_zero(self):
        rows = [point_row("S-real", "broadcast", 8.0), point_row("S-real", "join", 0.0)]
        summary = crossover_summary(rows)
        self.assertIsNone(summary["points"][0]["ratio"])
        self.assertEqual(summary["points"][0]["winner"], "broadcast")


class AggregateCostsTest(unittest.TestCase):
    """The interleaved design records one snapshot per call; per mode is sum/repeats."""

    def snapshot(self, write, tasks, source="rest", notes=None):
        return {"shuffle_read_bytes": write // 2, "shuffle_write_bytes": write,
                "num_tasks": tasks, "source": source, "notes": notes or []}

    def test_two_interleaved_calls_are_summed_then_divided_by_repeats(self):
        costs = [self.snapshot(100, 20), self.snapshot(140, 40)]
        result = aggregate_costs(costs, repeats=2)
        self.assertEqual(result["shuffle_write_bytes"], 120)
        self.assertEqual(result["shuffle_read_bytes"], 60)
        self.assertEqual(result["num_tasks"], 30)
        self.assertEqual(result["source"], "rest")

    def test_a_missing_snapshot_blanks_the_whole_field(self):
        costs = [self.snapshot(100, 20),
                 {"shuffle_read_bytes": None, "shuffle_write_bytes": None,
                  "num_tasks": None, "source": None, "notes": ["REST 不可用"]}]
        result = aggregate_costs(costs, repeats=2)
        self.assertIsNone(result["shuffle_write_bytes"])
        self.assertIsNone(result["shuffle_read_bytes"])
        self.assertIsNone(result["num_tasks"], "半截的求和比空值更糟")
        self.assertEqual(result["source"], "rest")
        self.assertTrue(result["notes"])

    def test_all_snapshots_unavailable_reports_no_source(self):
        costs = [{"shuffle_read_bytes": None, "shuffle_write_bytes": None,
                  "num_tasks": None, "source": None, "notes": ["REST 不可用"]}]
        self.assertIsNone(aggregate_costs(costs, repeats=1)["source"])

    def test_bad_arguments_are_refused(self):
        with self.assertRaises(ValueError):
            aggregate_costs([], repeats=1)
        with self.assertRaises(ValueError):
            aggregate_costs([self.snapshot(1, 1)], repeats=0)


class ContractTest(unittest.TestCase):
    def test_defaults_are_small_enough_for_a_ladder(self):
        args = parse_args([])
        self.assertEqual(args.queries, DEFAULT_QUERIES)
        self.assertEqual(args.topk, DEFAULT_TOPK)
        self.assertEqual(args.repeats, 2)
        self.assertEqual(args.algo, "simhash")
        self.assertEqual(args.partitions, 8)
        self.assertEqual(len(args.slices), 5)

    def test_both_modes_are_named(self):
        self.assertEqual(MODES, ("broadcast", "join"))

    def test_csv_header_covers_the_comparison(self):
        for field in ("label", "records", "rerank", "median_s", "broadcast_mb",
                      "shuffle_read_bytes", "shuffle_write_bytes", "tasks",
                      "identical_topk", "min_topk_overlap", "max_rank_shift",
                      "faster"):
            self.assertIn(field, E10_FIELDS)
        self.assertEqual(len(E10_FIELDS), len(set(E10_FIELDS)))


if __name__ == "__main__":
    unittest.main()
