"""Connected components -- task B-6 of handbook v3.0 section 14.

Contract of B-6:

    ==========  =====================================================================
    输出        ``results/clusters_<tier>.parquet``、迭代轮数、簇大小分布
    要求        迭代 ``join + reduceByKey(min)``，每 5 轮 checkpoint
    ==========  =====================================================================

The loop is handbook 8.8 verbatim.  One round of it is

    label(v) <- min( label(v), min{ label(u) : (v, u) in E } )

which needs both directions of every edge, because a neighbour has to be able to
*push* its label across the edge.  After ``k`` rounds a vertex holds the minimum
id within ``k`` hops, so a vertex stops changing on the round equal to its
distance from its component's minimum-id vertex.  The loop therefore runs

    rounds = 1 + max over components of eccentricity(component's min vertex)

which is at most ``diameter + 1`` and only *equals* it when the minimum-id vertex
happens to be peripheral.  E11 measures both and the gap is visible: at tau=0.75
the diameter is 20 while the loop converged in 16 rounds.  On a path the minimum
id is an endpoint, which is why the unit test sees exactly ``diameter + 1``.

One reading note on the handbook pseudocode, because it looks wrong at first
glance::

    nbr.join(labels).map(lambda kv: (kv[1][0], kv[1][1]))

The join key is the vertex ``x``; ``kv[1]`` is ``(neighbour y, label of x)``, so
the mapped pair is ``(y, label of x)`` -- x's label proposed *to* its neighbour.
The join is keyed on the wrong side of the edge, deliberately, and it is right.

Two things the pseudocode leaves out and the implementation has to supply:

* ``RDD.checkpoint()`` needs ``sc.setCheckpointDir()`` to have been called, and
  fails on the first round that reaches it otherwise;
* each round produces a new cached ``labels`` RDD.  Without unpersisting the
  previous one the driver accumulates one cached copy per round, which on a
  30-round run is exactly the memory pressure that made the first E8 pass
  useless.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from operator import add
from pathlib import Path
from typing import Iterable, Mapping
import argparse
import json
import tempfile
import time

from common.config import Config, load_config

__all__ = [
    "CLUSTER_FIELDS",
    "DEFAULT_CHECKPOINT_EVERY",
    "DEFAULT_MAX_ITERATIONS",
    "DESCRIPTION",
    "CCResult",
    "adjacency",
    "checkpoint_directory",
    "cluster_sizes",
    "connected_components",
    "count_changes",
    "diameter",
    "initial_labels",
    "label_round",
    "read_edges",
    "size_distribution",
    "write_clusters",
]

DESCRIPTION = "连通分量（契约 B-6）：迭代 join + reduceByKey(min)"

#: ``results/clusters_<tier>.parquet`` columns.
CLUSTER_FIELDS = ["id", "label", "size"]

#: Handbook 8.8: ``for it in range(30)``.
DEFAULT_MAX_ITERATIONS = 30
#: Handbook 8.8: ``if it % 5 == 4: labels.checkpoint()``.
DEFAULT_CHECKPOINT_EVERY = 5

#: Above this many vertices in one component the exact diameter is replaced by a
#: double sweep; the flag is reported so nobody quotes an approximation as exact.
EXACT_DIAMETER_LIMIT = 2000


# ---------------------------------------------------------------------------
# Graph primitives
# ---------------------------------------------------------------------------


def adjacency(edges, partitions: int | None = None):
    """``RDD[(a, b)]`` -> both directions, partitioned by vertex and cached.

    ``partitionBy`` is the one the handbook asks for: every round joins ``nbr``
    against ``labels``, so pinning the partitioner once keeps the join from
    re-shuffling on each of the up-to-30 rounds.
    """
    both = edges.flatMap(lambda pair: ((int(pair[0]), int(pair[1])),
                                       (int(pair[1]), int(pair[0]))))
    return both.partitionBy(partitions or _default_partitions(edges)).cache()


def _default_partitions(rdd) -> int:
    return int(rdd.context.defaultParallelism)


def initial_labels(adj, extra_vertices=None, partitions: int | None = None):
    """``RDD[(v, v)]`` for every vertex, optionally including isolated ones.

    The union is de-duplicated: a vertex that appears both in an edge and in the
    tier id list would otherwise be labelled twice, and the second copy would be
    counted as a second member of its own cluster.
    """
    keys = adj.keys().distinct(partitions) if partitions else adj.keys().distinct()
    if extra_vertices is not None:
        keys = keys.union(extra_vertices.map(int)).distinct(partitions)
    return keys.map(lambda vertex: (int(vertex), int(vertex)))


def label_round(adj, labels, partitions: int | None = None):
    """One min-propagation round (handbook 8.8).

    ``partitions`` must be passed, and this is the single most important line in
    the module.  PySpark's ``reduceByKey(min)`` without a partition count derives
    its output partitioning from ``_defaultReducePartitions()``, which for an RDD
    without a partitioner is the *parent's* partition count.  The parent here is
    ``union(join(adj, labels), labels)``, so the count becomes
    ``|join| + |labels|`` and then feeds the next round:

        4 -> 12 -> 24 -> 48 -> ... -> 124 by the fifth round

    A 30-round loop on the S tier would end in tens of thousands of partitions and
    never finish.  Passing the same ``P`` that :func:`adjacency` used keeps every
    round at ``P``; the union's ``2P`` map-side tasks are then reduced back to
    ``P`` instead of being adopted as the new width.
    """
    width = partitions or int(adj.getNumPartitions())
    return (
        adj.join(labels)
        .map(lambda kv: (kv[1][0], kv[1][1]))
        .union(labels)
        .reduceByKey(min, width)
    )


def count_changes(updated, previous) -> int:
    """How many vertices lowered their label this round."""
    return int(
        updated.join(previous)
        .filter(lambda kv: kv[1][0] != kv[1][1])
        .count()
    )


def cluster_sizes(labels):
    """``RDD[(v, label)]`` -> ``RDD[(label, size)]``."""
    return labels.map(lambda kv: (int(kv[1]), 1)).reduceByKey(add)


def size_distribution(sizes) -> dict[int, int]:
    """``RDD[(label, size)]`` -> ``{size: number of clusters of that size}``."""
    counts = sizes.map(lambda kv: (int(kv[1]), 1)).reduceByKey(add).collect()
    return {int(size): int(count) for size, count in sorted(counts)}


def diameter(edges: Iterable, limit: int = EXACT_DIAMETER_LIMIT) -> dict:
    """Exact diameter of the undirected graph, on the driver.

    Only sensible for the small near-duplicate graphs this project produces (the
    S tier has ~7,500 edges).  Components larger than ``limit`` vertices fall back
    to a double sweep and say so in ``exact`` -- an approximate diameter would
    silently weaken the rounds-vs-diameter claim E11 makes.
    """
    neighbours: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        a, b = int(a), int(b)
        if a == b:
            continue
        neighbours[a].add(b)
        neighbours[b].add(a)

    seen: set[int] = set()
    best = 0
    exact = True
    for start in neighbours:
        if start in seen:
            continue
        component: list[int] = []
        frontier = [start]
        seen.add(start)
        while frontier:
            node = frontier.pop()
            component.append(node)
            for other in neighbours[node]:
                if other not in seen:
                    seen.add(other)
                    frontier.append(other)
        if len(component) == 1:
            continue
        if len(component) > limit:
            exact = False
            far, _ = _bfs(neighbours, component[0])
            _, depth = _bfs(neighbours, far)
            best = max(best, depth)
            continue
        for node in component:
            _, depth = _bfs(neighbours, node)
            best = max(best, depth)
    return {"diameter": best, "exact": exact, "vertices": len(neighbours)}


def _bfs(neighbours: Mapping[int, set[int]], start: int) -> tuple[int, int]:
    """Return ``(farthest vertex reachable from start, its depth)``."""
    depth = {start: 0}
    frontier = [start]
    while frontier:
        following: list[int] = []
        for node in frontier:
            for other in neighbours[node]:
                if other not in depth:
                    depth[other] = depth[node] + 1
                    following.append(other)
        frontier = following
    farthest = max(depth, key=lambda node: depth[node])
    return farthest, depth[farthest]


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def checkpoint_directory(context, directory=None) -> Path:
    """Point Spark at a writable checkpoint directory and return it.

    ``RDD.checkpoint()`` throws ``SparkException: Checkpoint directory has not
    been set`` on the first round that uses it, so B-6 sets one before the loop
    instead of after it fails.  Default lives in the system temp dir: checkpoints
    are working data, not a result, and must not land in ``{results_root}``.
    """
    target = Path(directory) if directory is not None else (
        Path(tempfile.gettempdir()) / "lsh-image-checkpoint"
    )
    target.mkdir(parents=True, exist_ok=True)
    context.setCheckpointDir(str(target))
    return target


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@dataclass
class CCResult:
    """Everything one B-6 run produced."""

    tier: str
    vertices: int
    edges: int
    components: int
    iterations: int
    converged: bool
    max_iterations: int
    largest: int
    sizes: dict = field(default_factory=dict)
    labels: object = None
    elapsed_s: float = 0.0
    clusters_path: Path | None = None
    report_path: Path | None = None

    def describe(self) -> dict:
        return {
            "tier": self.tier,
            "vertices": self.vertices,
            "edges": self.edges,
            "components": self.components,
            "iterations": self.iterations,
            "converged": self.converged,
            "max_iterations": self.max_iterations,
            "largest": self.largest,
            "size_distribution": {str(size): count for size, count in self.sizes.items()},
            "elapsed_s": round(self.elapsed_s, 1),
        }


def write_clusters(labels, sizes, path) -> Path:
    """Persist ``(id, label, size)`` per vertex.

    The join is on the **label**, so the label side has to be the key.  Joining
    ``labels`` straight against ``sizes`` would key on the vertex id on the left
    and on the label on the right, which silently keeps only the vertices that
    happen to *be* their cluster's minimum id -- two rows out of five for a graph
    with a 3-cluster and a 2-cluster.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = (
        labels.map(lambda kv: (int(kv[1]), int(kv[0])))
        .join(sizes.map(lambda kv: (int(kv[0]), int(kv[1]))))
        .map(lambda kv: (int(kv[1][0]), int(kv[0]), int(kv[1][1])))
        .collect()
    )
    rows.sort()
    table = pa.table({
        "id": pa.array([row[0] for row in rows], pa.int64()),
        "label": pa.array([row[1] for row in rows], pa.int64()),
        "size": pa.array([row[2] for row in rows], pa.int64()),
    })
    pq.write_table(table, path)
    return path


def read_edges(context, path):
    """``RDD[(id_a, id_b)]`` from a B-5 ``edges_<algo>_<tier>.parquet``."""
    from pyspark.sql import SparkSession

    session = SparkSession.builder.getOrCreate()
    frame = session.read.parquet(str(path), columns=["id_a", "id_b"])
    return frame.rdd.map(lambda row: (int(row["id_a"]), int(row["id_b"])))


def connected_components(
    edges,
    *,
    tier: str = "S",
    partitions: int | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    checkpoint_dir=None,
    vertex_ids=None,
    clusters_path=None,
    report_path=None,
) -> CCResult:
    """Run handbook 8.8 and return labels, rounds and cluster sizes.

    ``vertex_ids`` (an RDD of ints) adds vertices that appear in no edge, so the
    output covers the whole tier instead of only the non-isolated images.
    """
    started = time.time()
    edges = edges.cache()
    edge_count = int(edges.count())

    adj = adjacency(edges, partitions)
    width = int(adj.getNumPartitions())
    checkpoint_directory(edges.context, checkpoint_dir)

    labels = initial_labels(adj, vertex_ids, width).cache()
    vertices = int(labels.count())

    iterations = 0
    converged = False
    while iterations < max_iterations:
        iterations += 1
        updated = label_round(adj, labels, width).cache()
        changed = count_changes(updated, labels)

        previous = labels
        labels = updated
        previous.unpersist()                    # see the module docstring
        if checkpoint_every and iterations % checkpoint_every == 0:
            labels.checkpoint()
        if changed == 0:
            converged = True
            break

    sizes = cluster_sizes(labels).cache()
    distribution = size_distribution(sizes)
    components = sum(distribution.values())
    largest = max(distribution) if distribution else 0

    result = CCResult(
        tier=tier.upper(), vertices=vertices, edges=edge_count,
        components=components, iterations=iterations, converged=converged,
        max_iterations=max_iterations, largest=largest, sizes=distribution,
        labels=labels, elapsed_s=time.time() - started,
    )
    if clusters_path is not None:
        result.clusters_path = write_clusters(labels, sizes, clusters_path)
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result.describe(), ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        result.report_path = path
    sizes.unpersist()
    adj.unpersist()
    edges.unpersist()
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", help="用于定位边文件名")
    parser.add_argument("--tier", default=None)
    parser.add_argument("--edges", type=Path, default=None,
                        help="edges_<algo>_<tier>.parquet，默认取 results_root")
    parser.add_argument("--partitions", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--all-vertices", action="store_true",
                        help="把 tier 里没有任何边的图也作为单点簇输出")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    out = Path(args.out) if args.out is not None else config.results_root
    edges_path = Path(args.edges) if args.edges is not None else (
        out / f"edges_{args.algo}_{tier.lower()}.parquet"
    )
    if not edges_path.exists():
        raise SystemExit(f"缺少边文件 {edges_path}（先跑 pipeline.near_dup 并给 --edges 路径）")

    print(f"=== B-6 连通分量：{edges_path.name} ===")
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"connected-components-{tier}")
    try:
        edges = read_edges(context, edges_path)
        vertex_ids = None
        if args.all_vertices:
            id_file = config.tier_id_file(tier)
            if id_file.is_file():
                ids = [int(line) for line in id_file.read_text(encoding="utf-8").split()]
                vertex_ids = context.parallelize(ids, int(edges.getNumPartitions()))
            else:
                print(f"  ! 找不到 {id_file}，只输出出现在边里的图")
        result = connected_components(
            edges, tier=tier, partitions=args.partitions,
            max_iterations=args.max_iterations, checkpoint_every=args.checkpoint_every,
            checkpoint_dir=args.checkpoint_dir, vertex_ids=vertex_ids,
            clusters_path=out / f"clusters_{tier.lower()}.parquet",
            report_path=out / f"clusters_{tier.lower()}_report.json",
        )
    finally:
        context.stop()

    print(f"  顶点        : {result.vertices:,}")
    print(f"  边          : {result.edges:,}")
    print(f"  簇          : {result.components:,}（最大 {result.largest:,}）")
    print(f"  迭代轮数    : {result.iterations}"
          + ("" if result.converged else "（未收敛，已达上限）"))
    print(f"  簇大小分布  : {result.sizes}")
    print(f"  耗时        : {result.elapsed_s:.1f} s")
    if result.clusters_path:
        print(f"  簇文件      : {result.clusters_path}")
    if result.report_path:
        print(f"  报告        : {result.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
