"""E11: cluster purity and round count across a similarity threshold grid.

Handbook B-9 asks E11 for "τ 网格下簇纯度、迭代轮数", and section 8.8 asks for the
chaining question to be discussed: at a low threshold A~B and B~C but A≁C, so
transitive closure merges images that are not themselves near-duplicates.  Purity
at increasing τ is what makes that visible, and the round count is the graph
diameter in disguise (B-6's loop runs until nothing changes, and after k rounds a
vertex holds the minimum within k hops).

Two things keep this affordable:

* **the candidate pairs do not depend on τ.**  Only verification does.  So the
  self-join runs once, the cosine is computed once at the lowest τ, and every
  higher τ is a filter over the same scored RDD -- no re-join per threshold;
* the connected components call reuses the same partitioner, so it adds only the
  edge shuffle.

Purity is measured against the Holidays ground truth (``gt_holidays.json``): the
query-to-positive relation is closed transitively and every image outside it is
its own singleton group, so merging two unrelated library images counts against
the purity rather than being invisible.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import time

import numpy as np

from common.config import load_config
from eval.spark_metrics import StageRecorder
from pipeline.build_index import ALGOS, build_index, params_from_config
from pipeline.connected_components import connected_components, diameter
from pipeline.near_dup import (
    SkewPolicy,
    default_verifier,
    self_join,
    verify_cosine,
    verify_hamming,
)

__all__ = [
    "DESCRIPTION",
    "E11_FIELDS",
    "gt_groups",
    "cluster_purity",
    "parse_thresholds",
    "run_threshold",
]

DESCRIPTION = "E11 连通分量：τ 网格下的簇纯度与迭代轮数"

E11_FIELDS = [
    "exp", "algo", "tier", "threshold", "edges", "vertices", "scored_pairs",
    "clusters", "multi_clusters", "singleton_clusters", "largest",
    "iterations", "converged", "diameter", "diameter_exact",
    "purity_multi", "purity_all", "elapsed_s",
    "shuffle_read_bytes", "shuffle_write_bytes", "notes",
]

MERGE_KEY = ("exp", "algo", "tier", "threshold")


def gt_groups(path) -> dict[int, int]:
    """``image id -> group id`` from ``gt_holidays.json``, closed transitively.

    A query and all of its positives end up under one root.  Images absent from
    the file are not in any group -- :func:`cluster_purity` gives each of them its
    own singleton group rather than ignoring them.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            return
        if root_left < root_right:
            parent[root_right] = root_left
        else:
            parent[root_left] = root_right

    for query, positives in raw.items():
        for positive in positives:
            union(int(query), int(positive))
        find(int(query))
    return {node: find(node) for node in list(parent)}


def cluster_purity(labels: list[tuple[int, int]], groups: dict[int, int],
                   minimum_size: int = 2) -> dict:
    """Share of each cluster that belongs to its single largest ground-truth group.

    ``minimum_size`` skips singleton clusters by default: an isolated image is
    trivially pure and would otherwise dominate the average and hide exactly the
    chaining failures the experiment is looking for.
    """
    clusters: dict[int, list[int]] = defaultdict(list)
    for vertex, label in labels:
        clusters[int(label)].append(int(vertex))

    multi = {label: members for label, members in clusters.items()
             if len(members) >= minimum_size}

    def share(selection: dict[int, list[int]]) -> float:
        correct = 0
        total = 0
        for members in selection.values():
            counts = Counter(groups.get(member, ("solo", member)) for member in members)
            correct += max(counts.values())
            total += len(members)
        return (correct / total) if total else 1.0

    return {
        "clusters": len(clusters),
        "multi_clusters": len(multi),
        "singleton_clusters": len(clusters) - len(multi),
        "largest": max((len(members) for members in clusters.values()), default=0),
        "purity_multi": share(multi),
        "purity_all": share(clusters),
    }


def parse_thresholds(text: str) -> list[float]:
    values = sorted({float(item) for item in text.split(",") if item.strip()})
    if not values:
        raise SystemExit("阈值网格为空")
    return values


def run_threshold(scored, tau: float, *, tier: str, partitions: int, groups,
                  edges_path=None, clusters_path=None, **kwargs):
    """Verify at ``tau`` (a filter on the once-scored pairs) and cluster the edges.

    ``edges_path``/``clusters_path`` are optional C-6 outputs: when given, the
    verified edges at this threshold and the connected-component labels are
    persisted so the demo's near-duplicate view can read real pairs (with their
    Hamming distance and this threshold) instead of the frozen fixture manifest.
    """
    started = time.time()
    filtered = scored.filter(lambda row: row[2] >= tau)
    edges = filtered.map(lambda row: (int(row[0]), int(row[1])))
    edges = edges.cache()
    edge_count = int(edges.count())
    label_pairs = edges.map(lambda pair: (pair[0], pair[1])).collect()
    shape = diameter(label_pairs)

    if edges_path is not None:
        from pipeline.near_dup import write_edges

        write_edges(filtered, edges_path)

    result = connected_components(
        edges, tier=tier, partitions=partitions, checkpoint_every=0,
        clusters_path=clusters_path, **kwargs
    )
    labels = [(int(vertex), int(label)) for vertex, label in result.labels.collect()]
    # The cache belongs to the caller once connected_components returns; a τ grid
    # would otherwise keep one cached label RDD per threshold alive.
    result.labels.unpersist()
    edges.unpersist()
    purity = cluster_purity(labels, groups)
    return {
        "threshold": tau,
        "edges": edge_count,
        "vertices": result.vertices,
        "iterations": result.iterations,
        "converged": result.converged,
        "diameter": shape["diameter"],
        "diameter_exact": shape["exact"],
        "elapsed_s": round(time.time() - started, 1),
        **purity,
    }


def hamming_ceiling(tau: float, bits: int = 64) -> int:
    """Distance ceiling for a similarity threshold ``tau`` in the Hamming family.

    ``verify_hamming`` emits ``score = 1 - d/64``, so ``tau = 0.875`` means
    ``d <= 8``.  Passing ``tau`` itself as the ceiling (``int(0.875) == 0``, as an
    earlier version did) would keep only exact hash collisions -- the family had
    never been swept, so ``simhash`` runs were unaffected.
    """
    return int(round(int(bits) * (1.0 - float(tau))))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--thresholds", default="0.75,0.80,0.85,0.90",
                        help="相似度阈值网格（汉明一族按 score = 1 - d/64 折算），逗号分隔")
    parser.add_argument("--partitions", type=int, default=None)
    parser.add_argument("--gt", type=Path, default=None, help="gt_holidays.json")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--write-clusters", type=float, default=None, metavar="TAU",
                        help="在该阈值落盘 edges_<algo>_<tier>.parquet 与 "
                             "clusters_<algo>_<tier>.parquet（C-6 演示读取）")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context
    from eval.spark_metrics import write_unified_csv

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    out = Path(args.out) if args.out is not None else config.results_root
    thresholds = parse_thresholds(args.thresholds)
    gt_path = Path(args.gt) if args.gt is not None else config.results_root / "gt_holidays.json"
    if not gt_path.is_file():
        raise SystemExit(f"缺少真值 {gt_path}（C-2 的 gt_holidays.json）")
    groups = gt_groups(gt_path)
    params = params_from_config(config, args.algo)
    verifier = default_verifier(args.algo)

    print(f"=== E11 连通分量：{args.algo} / {tier} / τ ∈ {thresholds} ===")
    print(f"  真值组: {len(set(groups.values()))} 组，{len(groups)} 张图")

    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e11-cc-{args.algo}-{tier}")
    rows: list[dict] = []
    try:
        index_result = build_index(context, config, args.algo, tier, params=params,
                                   partitions=args.partitions, with_stats=False)
        index = index_result.index
        partitions = int(index.getNumPartitions())
        started = time.time()
        pairs = self_join(index, SkewPolicy(mode="none"), partitions=partitions).cache()
        pair_count = int(pairs.count())
        print(f"  候选对: {pair_count:,}（共享一次，不随 τ 重算）  {time.time() - started:.0f}s",
              flush=True)

        from pipeline.query_batch import load_database

        db_ids, db_values = load_database(context, config, tier, args.algo)
        floor = thresholds[0]
        if verifier == "hamming":
            scored = verify_hamming(
                pairs, db_ids, db_values, hamming_ceiling(floor)).cache()
        else:
            scored = verify_cosine(pairs, db_ids, db_values, floor).cache()
        scored_pairs = int(scored.count())
        print(f"  τ ≥ {floor} 的打分对: {scored_pairs:,}", flush=True)

        write_tau = args.write_clusters
        recorder = StageRecorder(context)
        for tau in thresholds:
            recorder.start()
            persist = write_tau is not None and abs(tau - write_tau) < 1e-9
            paths = {}
            if persist:
                paths = {
                    "edges_path": out / f"edges_{args.algo}_{tier.lower()}.parquet",
                    "clusters_path": out / f"clusters_{args.algo}_{tier.lower()}.parquet",
                }
            row = run_threshold(scored, tau, tier=tier, partitions=partitions,
                                groups=groups, vertex_ids=None, **paths)
            cost = recorder.finish()
            row.update({
                "exp": "e11", "algo": args.algo, "tier": tier,
                "scored_pairs": scored_pairs,
                "shuffle_read_bytes": cost["shuffle_read_bytes"],
                "shuffle_write_bytes": cost["shuffle_write_bytes"],
                "notes": f"cost_source={cost['source']}",
            })
            rows.append(row)
            print(f"    τ={tau:<5} 边 {row['edges']:>7,}  簇 {row['clusters']:>6,}"
                  f"（≥2 的 {row['multi_clusters']:>5,}，最大 {row['largest']:>4}）"
                  f"  轮数 {row['iterations']:>2}  直径 {row['diameter']:>3}"
                  f"  纯度 {row['purity_multi']:.4f}  {row['elapsed_s']:.0f}s", flush=True)
            if persist:
                report = {
                    "algo": args.algo,
                    "tier": tier,
                    "threshold": tau,
                    "hamming_threshold": (hamming_ceiling(tau)
                                          if verifier == "hamming" else None),
                    "edges": row["edges"],
                    "vertices": row["vertices"],
                    "clusters": row["clusters"],
                    "multi_clusters": row["multi_clusters"],
                    "largest": row["largest"],
                    "iterations": row["iterations"],
                    "converged": row["converged"],
                    "purity_multi": row["purity_multi"],
                }
                report_path = out / f"clusters_{args.algo}_{tier.lower()}_report.json"
                report_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                print(f"    簇落盘: {paths['clusters_path']}", flush=True)
                print(f"    边落盘: {paths['edges_path']}", flush=True)
                print(f"    报告  : {report_path}", flush=True)
        scored.unpersist()
        pairs.unpersist()
    finally:
        context.stop()

    csv_path = out / f"e11_cc_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=MERGE_KEY, fieldnames=E11_FIELDS)
    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
