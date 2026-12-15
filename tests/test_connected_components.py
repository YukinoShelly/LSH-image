"""B-6: connected components must equal the union-find reference exactly.

The label is not arbitrary here -- handbook 8.8 propagates the **minimum** id, so
a vertex ends up labelled with the smallest id in its component.  That makes the
comparison exact rather than "up to a permutation of labels", and it also means
the round count is observable: after k rounds a vertex holds the minimum within
k hops, so the loop runs until nothing changes and the count tracks the graph
diameter.

Two concrete shapes pin that down: a 5-vertex path runs 5 rounds (4 for the
minimum to travel end to end, 1 to notice nothing changed) while a 4-vertex star
runs 2, because one round already reaches every leaf.
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config
from pipeline.connected_components import (
    CLUSTER_FIELDS,
    CCResult,
    adjacency,
    connected_components,
    diameter,
    initial_labels,
    label_round,
)

try:
    import pyspark                                        # noqa: F401
    from common.spark_session import create_context
    PYSPARK_AVAILABLE = True
except ImportError:                                       # pragma: no cover
    PYSPARK_AVAILABLE = False

PARTITIONS = 4


# ---------------------------------------------------------------------------
# Pure-Python reference
# ---------------------------------------------------------------------------


def reference_labels(edges, extra_vertices=()):
    """Union-find with the smaller id as the root -- same output as min-propagation."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            return
        if root_left < root_right:
            parent[root_right] = root_left
        else:
            parent[root_left] = root_right

    for a, b in edges:
        union(int(a), int(b))
    for vertex in extra_vertices:
        find(int(vertex))
    return {node: find(node) for node in list(parent)}


class DiameterTest(unittest.TestCase):
    def test_path_of_five_has_diameter_four(self):
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        self.assertEqual(diameter(edges)["diameter"], 4)
        self.assertTrue(diameter(edges)["exact"])

    def test_star_has_diameter_two(self):
        edges = [(0, 1), (0, 2), (0, 3)]
        self.assertEqual(diameter(edges)["diameter"], 2)

    def test_single_edge_has_diameter_one(self):
        self.assertEqual(diameter([(7, 9)])["diameter"], 1)

    def test_empty_graph_has_diameter_zero(self):
        self.assertEqual(diameter([])["diameter"], 0)

    def test_self_loops_are_ignored(self):
        self.assertEqual(diameter([(5, 5)])["diameter"], 0)

    def test_a_cycle_of_four_has_diameter_two(self):
        self.assertEqual(diameter([(0, 1), (1, 2), (2, 3), (3, 0)])["diameter"], 2)

    def test_disconnected_graph_takes_the_largest_component(self):
        edges = [(0, 1), (1, 2), (2, 3), (10, 11)]
        self.assertEqual(diameter(edges)["diameter"], 3)

    def test_parallel_edges_do_not_change_anything(self):
        self.assertEqual(diameter([(0, 1), (0, 1), (1, 2)])["diameter"], 2)

    def test_oversized_components_are_reported_as_approximate(self):
        edges = [(index, index + 1) for index in range(10)]
        result = diameter(edges, limit=3)
        self.assertFalse(result["exact"])
        self.assertGreater(result["diameter"], 0)

    def test_vertex_count_excludes_isolated_nodes(self):
        self.assertEqual(diameter([(0, 1), (2, 3)])["vertices"], 4)


@unittest.skipUnless(PYSPARK_AVAILABLE, "需要 pyspark 才能验证分布式连通分量")
class LocalComponentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.config = Config(
            seed=20240601, tier="S",
            tiers={"S": ["holidays"], "M": ["holidays"], "L": ["holidays"]},
            paths={
                "data_root": cls.root / "data",
                "results_root": cls.root / "results",
                "features_dir": cls.root / "data" / "features",
                "figures_dir": cls.root / "figures",
            },
            feature={"model": "dinov2", "whiten_dim": 256},
            simhash={"bands": 4, "rows": 3, "multiprobe_m": 1, "family": "simhash"},
            minhash={"hashes": 16, "bands": 4, "rows": 4, "quant": 100, "family": "minhash"},
            mih={"segments": 8},
            index={"partitions": PARTITIONS, "bucket_cap": 0, "cache": True},
            query={"topk": 100, "chunk": 8},
        )
        cls.context = create_context(cls.config, master=f"local[{PARTITIONS}]")

    @classmethod
    def tearDownClass(cls):
        cls.context.stop()
        cls._tmp.cleanup()

    def run_cc(self, edges, **kwargs):
        rdd = self.context.parallelize([(int(a), int(b)) for a, b in edges], PARTITIONS)
        return connected_components(rdd, tier="S", partitions=PARTITIONS, **kwargs)

    def labels_of(self, result):
        return {int(vertex): int(label) for vertex, label in result.labels.collect()}

    # ---- correctness --------------------------------------------------

    def test_path_matches_the_reference(self):
        edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
        result = self.run_cc(edges)
        self.assertEqual(self.labels_of(result), reference_labels(edges))
        self.assertEqual(result.iterations, 5)
        self.assertTrue(result.converged)

    def test_star_matches_the_reference(self):
        edges = [(0, 1), (0, 2), (0, 3)]
        result = self.run_cc(edges)
        self.assertEqual(self.labels_of(result), reference_labels(edges))
        self.assertEqual(result.iterations, 2, "一轮就到所有叶子，第二轮只是确认无变化")

    def test_two_components_keep_their_own_minimum(self):
        edges = [(10, 11), (11, 12), (20, 21)]
        result = self.run_cc(edges)
        self.assertEqual(self.labels_of(result), reference_labels(edges))
        self.assertEqual(result.components, 2)
        self.assertEqual(result.largest, 3)

    def test_a_cycle_converges(self):
        edges = [(5, 6), (6, 7), (7, 8), (8, 5)]
        result = self.run_cc(edges)
        self.assertEqual(self.labels_of(result), reference_labels(edges))
        self.assertEqual(result.components, 1)

    def test_random_graph_matches_the_reference(self):
        import numpy as np

        rng = np.random.default_rng(17)
        edges = set()
        for _ in range(120):
            a, b = rng.integers(0, 60, size=2).tolist()
            if a != b:
                edges.add((min(a, b), max(a, b)))
        edges = sorted(edges)
        result = self.run_cc(edges)
        self.assertEqual(self.labels_of(result), reference_labels(edges))

    def test_isolated_vertices_become_singleton_clusters(self):
        edges = [(0, 1), (1, 2)]
        extras = self.context.parallelize([0, 1, 2, 90, 91], PARTITIONS)
        result = self.run_cc(edges, vertex_ids=extras)
        self.assertEqual(self.labels_of(result),
                         reference_labels(edges, extra_vertices=[90, 91]))
        self.assertEqual(result.vertices, 5)
        self.assertEqual(result.sizes[1], 2, "两个孤立点各自成 1 张的簇")

    def test_edges_are_treated_as_undirected(self):
        result = self.run_cc([(8, 3), (3, 5)])
        self.assertEqual(self.labels_of(result), {3: 3, 5: 3, 8: 3})

    # ---- rounds, checkpoints and termination --------------------------

    def test_partition_count_stays_put_across_rounds(self):
        """The trap that made the first run hang: reduceByKey without a width.

        PySpark takes ``numPartitions`` from the parent's partition count when it
        is not given.  The parent here is ``union(join, labels)``, so each round
        would adopt ``|join| + |labels|`` as its new width.
        """
        edges = [(index, index + 1) for index in range(4)]
        rdd = self.context.parallelize(edges, PARTITIONS)
        adj = adjacency(rdd, PARTITIONS)
        labels = initial_labels(adj, None, PARTITIONS)
        widths = []
        for _ in range(3):
            labels = label_round(adj, labels, PARTITIONS)
            widths.append(labels.getNumPartitions())
        self.assertEqual(widths, [PARTITIONS] * 3)

    def test_reduce_by_key_without_a_width_adopts_the_union(self):
        """Pins the reason, not just the fix.

        PySpark's ``_defaultReducePartitions`` returns ``self.getNumPartitions()``
        when ``spark.default.parallelism`` is unset -- and the parent of this
        ``reduceByKey`` is the ``union(join, labels)``, so the width grows with
        every round.  ``label_round`` would not show it (it falls back to ``adj``'s
        width), which is why the raw operators are spelled out here.
        """
        self.assertFalse(self.context._conf.contains("spark.default.parallelism"))
        edges = [(index, index + 1) for index in range(4)]
        rdd = self.context.parallelize(edges, PARTITIONS)
        adj = adjacency(rdd, PARTITIONS)
        labels = initial_labels(adj, None, PARTITIONS)
        naive = (
            adj.join(labels)
            .map(lambda kv: (kv[1][0], kv[1][1]))
            .union(labels)
            .reduceByKey(min)
        )
        self.assertGreater(naive.getNumPartitions(), PARTITIONS,
                           "不传分区数时 PySpark 会沿用 union 的宽度，必须先看到它变大")

    def test_round_count_follows_the_diameter(self):
        """On a path the minimum id is an endpoint, so rounds = diameter + 1.

        In general the loop stops after ``eccentricity(min-id vertex) + 1`` rounds,
        which is at most ``diameter + 1`` and can be strictly less: E11 measured a
        graph with diameter 20 that converged in 16 rounds.
        """
        for length in (3, 4, 5):
            edges = [(index, index + 1) for index in range(length - 1)]
            result = self.run_cc(edges)
            self.assertEqual(result.iterations, diameter(edges)["diameter"] + 1,
                             f"path of {length} vertices")

    def test_round_cap_stops_the_loop_without_converging(self):
        edges = [(index, index + 1) for index in range(6)]
        result = self.run_cc(edges, max_iterations=2)
        self.assertEqual(result.iterations, 2)
        self.assertFalse(result.converged)
        self.assertGreater(result.components, 1, "两轮不足以把整条链压成一个簇")

    def test_checkpointing_every_round_does_not_break_the_loop(self):
        edges = [(index, index + 1) for index in range(5)]
        result = self.run_cc(edges, checkpoint_every=1,
                             checkpoint_dir=self.root / "checkpoint")
        self.assertEqual(self.labels_of(result), reference_labels(edges))
        self.assertTrue(result.converged)

    def test_checkpoint_directory_is_created_when_missing(self):
        target = self.root / "fresh" / "checkpoint"
        self.assertFalse(target.exists())
        self.run_cc([(0, 1)], checkpoint_every=1, checkpoint_dir=target)
        self.assertTrue(target.is_dir())

    # ---- outputs ------------------------------------------------------

    def test_clusters_parquet_has_the_contract_columns(self):
        import pyarrow.parquet as pq

        edges = [(0, 1), (1, 2), (10, 11)]
        path = self.root / "clusters_s.parquet"
        result = self.run_cc(edges, clusters_path=path)
        table = pq.read_table(path)
        self.assertEqual(table.column_names, CLUSTER_FIELDS)
        self.assertEqual(table.num_rows, 5)
        sizes = dict(zip(table.column("id").to_pylist(), table.column("size").to_pylist()))
        self.assertEqual(sizes, {0: 3, 1: 3, 2: 3, 10: 2, 11: 2})
        self.assertEqual(result.clusters_path, path)

    def test_size_distribution_counts_clusters_not_vertices(self):
        edges = [(0, 1), (1, 2), (10, 11), (20, 21), (21, 22)]
        result = self.run_cc(edges)
        self.assertEqual(result.sizes, {2: 1, 3: 2})
        self.assertEqual(result.components, 3)
        self.assertEqual(result.largest, 3)

    def test_report_json_records_rounds_and_distribution(self):
        import json

        path = self.root / "clusters_s_report.json"
        self.run_cc([(0, 1), (1, 2)], report_path=path)
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["components"], 1)
        self.assertEqual(report["size_distribution"], {"3": 1})
        self.assertTrue(report["converged"])
        self.assertEqual(report["edges"], 2)

    def test_lone_edges_are_one_pair_clusters(self):
        edges = [(100, 200), (300, 400)]
        result = self.run_cc(edges)
        self.assertEqual(result.sizes, {2: 2})
        self.assertEqual(result.iterations, 2, "一轮扩散，一轮确认")


if __name__ == "__main__":
    unittest.main()
