"""E8: bucket-size long tail, and what the three skew policies cost and lose.

Handbook B-9 asks E8 for "桶大小长尾图；三种模式的成本与召回".

The three families are not interchangeable here, and measuring the S tier first
is what shows it:

    family    buckets   mean    max     candidate pairs   pairs from >100-image buckets
    minhash    35,679   28.8   3,712       254,041,948   97.6%  (5.8% of buckets)
    simhash   131,072   31.4     162        71,719,062    0.2%  (0.02% of buckets)
    mih         1,920  133.7     920        24,205,666   92.9%  (58% of buckets)

So MinHash is the family that actually needs governing: 2.5 billion-scale pair
enumeration is what "不处理" costs, and 5.8% of its buckets produce 97.6% of it.
SimHash is nearly uniform (max bucket 162) -- governing it is a formality.  MIH
is skewed in a different way: its buckets are *inherently* large because 8
segments of 8 bits leave only 256 distinguishable values per segment.

Recall is measured against the ungoverned baseline and needs no set intersection:
`truncate` and `split` only ever *remove* candidate pairs, and verification is
per-pair, so

    recall = |edges_policy| / |edges_none|

is exact.  The baseline is `mode=none`, which this script runs once per family.

**Caps have to be chosen inside each family's own tail.** A cap above the largest
bucket is a no-op, and the script will happily prove it for you: the first pass
ran simhash with M in {200, 500, 1000} and all seven policies returned exactly
`mode=none`'s numbers, because simhash's largest bucket is 162.  The default caps
are therefore passed per family on the command line -- minhash and mih use
{200, 500, 1000}, simhash uses {50, 100, 150}.

Cost comes from B-7 (`StageRecorder`), snapshotted around each policy so the
index build is not charged to the first policy alone.  Recall and cost have no
column in contract 16.5 -- 16.5's `cand_rate` is "average candidates divided by
library size", a different quantity from "candidate pairs divided by all pairs"
-- so E8 writes its own table rather than misreporting under a contract name.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from common.config import load_config
from eval.spark_metrics import StageRecorder, write_unified_csv
from pipeline.build_index import ALGOS, build_index, params_from_config
from pipeline.near_dup import SkewPolicy, near_dup

__all__ = [
    "DESCRIPTION",
    "E8_FIELDS",
    "TAIL_FIELDS",
    "backfill_recall",
    "bucket_tail",
    "policy_grid",
    "run_algo",
]

DESCRIPTION = "E8 倾斜治理：桶大小长尾与三种模式的成本-召回"

#: E8's own table.  Mode/cap/sub_bits identify a row together with (algo, tier).
E8_FIELDS = [
    "exp", "algo", "tier", "mode", "cap", "sub_bits",
    "images", "buckets", "candidates", "edges",
    "truncated_buckets", "truncated_images", "dropped_pairs",
    "split_buckets", "split_sub_buckets", "split_pairs",
    "recall_vs_none", "verifier", "threshold",
    "elapsed_s", "shuffle_read_bytes", "shuffle_write_bytes", "notes",
]

#: Long-tail data for the figure: one row per distinct bucket size.
TAIL_FIELDS = ["algo", "tier", "size", "buckets", "pairs", "bucket_pct", "pair_pct"]

MERGE_KEY = ("exp", "algo", "tier", "mode", "cap", "sub_bits")


def bucket_tail(index, partitions: int) -> tuple[list[tuple[int, int]], int]:
    """``[(size, count)]`` ascending plus the exact candidate-pair total.

    One ``groupByKey`` on the already-partitioned index, so no shuffle, and the
    totals are exact rather than sampled -- the tail is the whole point, and a
    sampled tail would miss the 3,712-image bucket.
    """
    sizes = index.groupByKey(partitions).mapValues(len)
    histogram = sizes.map(lambda kv: (int(kv[1]), 1)).reduceByKey(lambda a, b: a + b)
    rows = sorted((int(size), int(count)) for size, count in histogram.collect())
    pairs = int(sizes.map(lambda kv: kv[1] * (kv[1] - 1) // 2).sum())
    return rows, pairs


def tail_rows(algo: str, tier: str, histogram) -> list[dict]:
    """Cumulative percentages from the large end, for the long-tail figure."""
    total_buckets = sum(count for _, count in histogram)
    total_pairs = sum(size * (size - 1) // 2 * count for size, count in histogram)
    rows = []
    seen_buckets = 0
    seen_pairs = 0
    for size, count in sorted(histogram, reverse=True):
        pairs = size * (size - 1) // 2 * count
        seen_buckets += count
        seen_pairs += pairs
        rows.append({
            "algo": algo, "tier": tier, "size": size, "buckets": count, "pairs": pairs,
            "bucket_pct": round(100.0 * seen_buckets / total_buckets, 4) if total_buckets else 0.0,
            "pair_pct": round(100.0 * seen_pairs / total_pairs, 4) if total_pairs else 0.0,
        })
    return rows


def policy_grid(caps, modes, include_none: bool = True) -> list[SkewPolicy]:
    """``none`` first, then every (mode, cap) pair -- ``none`` is the recall baseline."""
    policies: list[SkewPolicy] = []
    if include_none:
        policies.append(SkewPolicy(mode="none"))
    for mode in modes:
        for cap in caps:
            policies.append(SkewPolicy(mode=mode, cap=int(cap), sub_bits=4))
    return policies


def run_algo(context, config, algo: str, tier: str, *, policies, index_result=None,
             threshold=None, verifier=None, features_path=None, phash_path=None,
             histogram=None, partitions=None) -> list[dict]:
    """Run every policy against one shared index and return the E8 rows."""
    params = params_from_config(config, algo)
    geometry = params.describe()
    if index_result is None:
        started = time.time()
        index_result = build_index(context, config, algo, tier, params=params,
                                   features_path=features_path, phash_path=phash_path,
                                   partitions=partitions, with_stats=False)
        print(f"  索引已建：{int(index_result.index.getNumPartitions())} 分区，"
              f"建索引 {time.time() - started:.1f} s", flush=True)
    index = index_result.index
    if histogram is None:
        histogram, _ = bucket_tail(index, int(index.getNumPartitions()))

    recorder = StageRecorder(context)
    reference_edges = None
    rows: list[dict] = []
    for policy in policies:
        print(f"    {algo:>8} {policy.tag:<14} ...", end=" ", flush=True)
        recorder.start()
        result = near_dup(
            context, config, algo, tier,
            policy=policy, verifier=verifier, threshold=threshold,
            params=params, index_result=index_result,
            features_path=features_path, phash_path=phash_path,
            report_path=None,
        )
        cost = recorder.finish()
        if policy.mode == "none":
            reference_edges = result.edges
        recall = (result.edges / reference_edges) if reference_edges else None
        print(f"候选 {result.candidates:,}  边 {result.edges:,}  "
              f"召回 {recall if recall is None else round(recall, 4)}  "
              f"{result.elapsed_s:.0f}s", flush=True)
        rows.append({
            "exp": "e08",
            "algo": algo,
            "tier": tier,
            "mode": policy.mode,
            "cap": policy.cap if policy.mode != "none" else "",
            "sub_bits": policy.sub_bits if policy.mode == "split" else "",
            "images": result.images,
            "buckets": result.stats["buckets"],
            "candidates": result.candidates,
            "edges": result.edges,
            "truncated_buckets": result.stats["truncated_buckets"],
            "truncated_images": result.stats["truncated_images"],
            "dropped_pairs": result.stats["dropped_pairs"],
            "split_buckets": result.stats["split_buckets"],
            "split_sub_buckets": result.stats["split_sub_buckets"],
            "split_pairs": result.stats["split_pairs"],
            "recall_vs_none": "" if recall is None else round(recall, 6),
            "verifier": result.verifier,
            "threshold": result.threshold,
            "elapsed_s": round(result.elapsed_s, 1),
            "shuffle_read_bytes": cost["shuffle_read_bytes"],
            "shuffle_write_bytes": cost["shuffle_write_bytes"],
            "notes": (f"geometry b={geometry['bands']} r={geometry['rows']}; "
                      f"cost_source={cost['source']}"),
        })
    return rows


def backfill_recall(path) -> int:
    """Fill ``recall_vs_none`` for every row that has a baseline in the same file.

    Recall only needs ``edges_policy / edges_none``, and both numbers are already
    columns of this table -- so the baseline can be measured in a *later* run (the
    MinHash ``none`` pass is a separate, hours-long invocation) and stitched in
    afterwards instead of forcing all seven policies through one process.  Without
    this the governed MinHash rows would keep the blank the earlier run wrote.
    """
    path = Path(path)
    rows = None
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    baselines = {
        (row["algo"], row["tier"]): int(row["edges"])
        for row in rows if row["mode"] == "none" and row["edges"]
    }
    changed = 0
    for row in rows:
        base = baselines.get((row["algo"], row["tier"]))
        if not base:
            continue
        value = f"{int(row['edges']) / base:.6f}"
        if str(row.get("recall_vs_none", "")) != value:
            changed += 1
        row["recall_vs_none"] = value
    if changed:
        write_unified_csv(path, rows, key=MERGE_KEY, fieldnames=E8_FIELDS)
    return changed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algos", nargs="+", default=["minhash", "simhash", "mih"],
                        choices=ALGOS)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--caps", type=int, nargs="+", default=[200, 500, 1000])
    parser.add_argument("--modes", nargs="+", default=["truncate", "split"],
                        choices=("truncate", "split"))
    parser.add_argument("--no-none", dest="none", action="store_false",
                        help="跳过 none 基线（它的候选对最多，MinHash 约 2.5 亿对）")
    parser.add_argument("--only-none", action="store_true",
                        help="只跑 none 基线（MinHash 的它可能要跑一小时，单独计时）")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--verifier", default=None, choices=("cosine", "hamming"))
    parser.add_argument("--partitions", type=int, default=None)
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
    policies = (policy_grid(args.caps, args.modes, include_none=True)[:1]
                if args.only_none else policy_grid(args.caps, args.modes,
                                                  include_none=args.none))

    print(f"=== E8 倾斜治理：{', '.join(args.algos)} / {tier} ===")
    print(f"  策略: {', '.join(policy.tag for policy in policies)}")

    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e08-skew-{tier}")
    rows: list[dict] = []
    tails: list[dict] = []
    try:
        for algo in args.algos:
            print(f"  --- {algo} ---", flush=True)
            params = params_from_config(config, algo)
            index_result = build_index(context, config, algo, tier, params=params,
                                       partitions=args.partitions, with_stats=False)
            partitions = int(index_result.index.getNumPartitions())
            histogram, pairs = bucket_tail(index_result.index, partitions)
            largest = histogram[-1][0]
            print(f"    桶 {sum(c for _, c in histogram):,}，候选对 {pairs:,}，最大桶 {largest}",
                  flush=True)
            tails.extend(tail_rows(algo, tier, histogram))
            rows.extend(run_algo(
                context, config, algo, tier, policies=policies,
                index_result=index_result, threshold=args.threshold,
                verifier=args.verifier, histogram=histogram,
            ))
    finally:
        context.stop()

    csv_path = out / f"e08_skew_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=MERGE_KEY, fieldnames=E8_FIELDS)
    backfilled = backfill_recall(csv_path)
    tail_path = out / f"e08_bucket_tail_{tier.lower()}.csv"
    write_unified_csv(tail_path, tails, key=("algo", "tier", "size"),
                      fieldnames=TAIL_FIELDS)

    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）与 {tail_path}（{len(tails)} 行）===")
    if backfilled:
        print(f"  已回填 {backfilled} 行的 recall_vs_none（来自同文件里的 none 基线）")
    print(f"  {'algo':>8} {'mode':<10} {'cap':>5} {'候选对':>13} {'边':>9} {'召回':>7} "
          f"{'耗时':>7} {'写 MB':>8}")
    for row in rows:
        write_mb = ("-" if row["shuffle_write_bytes"] is None
                    else f"{row['shuffle_write_bytes'] / 1048576:.1f}")
        recall = row["recall_vs_none"]
        print(f"  {row['algo']:>8} {row['mode']:<10} {str(row['cap']):>5} "
              f"{row['candidates']:>13,} {row['edges']:>9,} "
              f"{('-' if recall == '' else f'{recall:.4f}'):>7} "
              f"{row['elapsed_s']:>7.0f} {write_mb:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
