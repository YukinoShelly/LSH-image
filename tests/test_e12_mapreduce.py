"""E12's pure parts: parsing Hadoop's log, comparing the two bucket tables.

The MapReduce job itself needs Hadoop 1.2.1 + JDK 8 and is run from
``experiments/e12_mapreduce.py``; the Java source is
``experiments/mapreduce/src/com/example/bandindex/``.  What is tested here is the
bookkeeping that turns its console output into a row comparable with Spark's
side, plus the check that both engines really built the same inverted index.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e12_mapreduce import (
    E12_FIELDS,
    MERGE_KEY,
    compare_outputs,
    parse_mapreduce_output,
    posting_lists,
    summarise,
)

#: A trimmed slice of the real console log (Hadoop 1.2.1 keeps task counters in
#: legacy groups and prints them in the middle of job progress output).
HADOOP_LOG = """
26/12/16 00:56:25 INFO mapred.JobClient:     Launched map tasks=8
26/12/16 00:56:25 INFO mapred.JobClient:     Launched reduce tasks=2
E12_RESULT elapsed_ms=39200
E12_COUNTER FileSystemCounters.HDFS_BYTES_READ=62255392
E12_COUNTER FileSystemCounters.HDFS_BYTES_WRITTEN=37783290
E12_COUNTER com.example.bandindex.BandIndex$BandCounters.BUCKETS_WRITTEN=131072
E12_COUNTER org.apache.hadoop.mapred.Task$Counter.MAP_INPUT_RECORDS=4108544
E12_COUNTER org.apache.hadoop.mapred.Task$Counter.MAP_OUTPUT_BYTES=65736704
E12_COUNTER org.apache.hadoop.mapred.Task$Counter.REDUCE_SHUFFLE_BYTES=73953888
E12_COUNTER org.apache.hadoop.mapred.Task$Counter.SPILLED_RECORDS=12325632
"""


class ParseMapreduceLogTest(unittest.TestCase):
    def test_elapsed_and_task_counts_are_read(self):
        parsed = parse_mapreduce_output(HADOOP_LOG)
        self.assertEqual(parsed["elapsed_ms"], 39200)
        self.assertEqual(parsed["map_tasks"], 8)
        self.assertEqual(parsed["reduce_tasks"], 2)

    def test_counters_are_available_by_both_full_and_short_name(self):
        counters = parse_mapreduce_output(HADOOP_LOG)["counters"]
        self.assertEqual(counters["org.apache.hadoop.mapred.Task$Counter.MAP_INPUT_RECORDS"],
                         4108544)
        self.assertEqual(counters["MAP_INPUT_RECORDS"], 4108544,
                         "Hadoop 1.2.1 的组名是旧的 org.apache.hadoop.mapred.*，"
                         "只按短名取才拿得到数")
        self.assertEqual(counters["REDUCE_SHUFFLE_BYTES"], 73953888)
        self.assertEqual(counters["BUCKETS_WRITTEN"], 131072)
        self.assertEqual(counters["HDFS_BYTES_READ"], 62255392)

    def test_a_log_without_markers_gives_an_empty_result_not_an_error(self):
        parsed = parse_mapreduce_output("26/12/16 INFO: nothing useful here")
        self.assertEqual(parsed["counters"], {})
        self.assertNotIn("elapsed_ms", parsed)

    def test_negative_and_zero_counters_are_kept(self):
        parsed = parse_mapreduce_output(
            "E12_COUNTER Some.Group.FEATURE_X=-1\nE12_COUNTER Some.Group.ZERO=0\n")
        self.assertEqual(parsed["counters"]["FEATURE_X"], -1)
        self.assertEqual(parsed["counters"]["ZERO"], 0)


class PostingListTest(unittest.TestCase):
    def test_lines_become_sorted_buckets(self):
        buckets = posting_lists(["17\t1,2,3", "34\t4", "17\t5"])
        self.assertEqual(sorted(buckets), [17, 34])
        self.assertEqual(buckets[17], [1, 2, 3, 5])
        self.assertEqual(buckets[34], [4])

    def test_blank_and_malformed_lines_are_skipped(self):
        buckets = posting_lists(["", "  ", "no-tab-here", "9\t", "9\t7"])
        self.assertEqual(buckets, {9: [7]})

    def test_empty_input_is_an_empty_table(self):
        self.assertEqual(posting_lists([]), {})


class CompareOutputsTest(unittest.TestCase):
    def test_identical_tables(self):
        table = {1: [10, 11], 2: [12], 3: [13, 14, 15]}
        result = compare_outputs(table, {key: list(values) for key, values in table.items()})
        self.assertTrue(result["identical"])
        self.assertEqual(result["buckets_left"], 3)
        self.assertEqual(result["pairs_left"], 6)
        self.assertEqual(result["max_bucket_left"], 3)
        self.assertEqual(result["only_left"], 0)
        self.assertEqual(result["differing_buckets"], 0)

    def test_a_different_member_list_is_reported(self):
        result = compare_outputs({1: [10, 11]}, {1: [10, 12]})
        self.assertFalse(result["identical"])
        self.assertEqual(result["differing_buckets"], 1)
        self.assertEqual(result["example_difference"], [1])

    def test_missing_buckets_are_reported_per_side(self):
        result = compare_outputs({1: [10]}, {2: [10]})
        self.assertFalse(result["identical"])
        self.assertEqual(result["only_left"], 1)
        self.assertEqual(result["only_right"], 1)
        self.assertEqual(result["differing_buckets"], 0)

    def test_order_inside_a_bucket_matters(self):
        """Posting lists are sorted by both engines, so a different order is a diff."""
        self.assertFalse(compare_outputs({1: [10, 11]}, {1: [11, 10]})["identical"])


class SummariseTest(unittest.TestCase):
    def test_median_min_max(self):
        summary = summarise([11.36, 9.79])
        self.assertEqual(summary["repeats"], 2)
        self.assertEqual(summary["median_s"], 10.57)
        self.assertEqual((summary["min_s"], summary["max_s"]), (9.79, 11.36))

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            summarise([])


class ContractTest(unittest.TestCase):
    def test_the_header_carries_both_engines_columns(self):
        for field in ("engine", "input_pairs", "input_mb", "parallelism", "median_s",
                      "shuffle_write_bytes", "reduce_shuffle_bytes", "map_output_bytes",
                      "hdfs_read_bytes", "hdfs_write_bytes", "tasks", "cpu_ms",
                      "spilled_records", "buckets"):
            self.assertIn(field, E12_FIELDS)
        self.assertEqual(len(E12_FIELDS), len(set(E12_FIELDS)))

    def test_merge_key_fields_exist_in_the_header(self):
        for field in MERGE_KEY:
            self.assertIn(field, E12_FIELDS)


if __name__ == "__main__":
    unittest.main()
