"""E10: where does broadcast reranking stop paying, and join take over?

Handbook B-9 asks E10 for "broadcast vs join 交叉点".  Both rerank modes already
exist in ``pipeline/query_batch.py`` and are known to produce the same Top-k
(``tests/test_pipeline_local.py::test_both_rerank_modes_agree``), so this script
only has to measure **cost** as the library grows and report where the curves
cross.

What the two modes actually cost
--------------------------------
``broadcast`` (handbook 8.5's form): the driver collects the whole library matrix
(``load_database``) and every task receives a copy.  Its network bill is roughly
``n * dim * 4 bytes * <number of tasks>``, and the driver needs ``n * dim * 4``
bytes of heap.

``join``: no collect; candidate pairs are shuffled by id onto the library
vectors, then by query id onto the query vectors.  Its bill is one shuffle of the
feature table plus the two pair shuffles, and the driver holds nothing.

So the two modes scale on different axes -- broadcast grows with *tasks*, join
grows with *records* -- and the crossing point is a real question, not a
preference.  It is also the question a reader of the report will ask about the
5% candidate-rate design: the rerank stage is where the candidate list gets
turned back into full vectors.

The ladder
----------
M and L need MIRFLICKR/COCO, which this project never had, so as in E4 the ladder
is the real S tier (32,098) **plus** synthetic slices at 32k / 64k / 96k / 128k /
160k from B-8's tier.  S-real is kept as its own point so the reader can see
whether the synthetic points are representative.

Each point builds the index once and then runs **both** modes against that same
index with the same queries, the same ``(b, r, m, k)``: only the rerank strategy
differs.  Cost comes from B-7 (``StageRecorder``) per repeat, one warm-up run per
mode is discarded, and the reported number is the median of ``--repeats``.

Two things are recorded beyond time, because a cost curve that silently changes
the answer is worthless: ``identical_topk`` (did both modes return the same id
lists?) and ``max_score_delta`` (largest per-hit cosine difference).  They are
expected to be True and ~1e-7; if they are not, the timing comparison is void.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from common.config import load_config
from data_prep.synth_features import SYNTH_ID_PREFIX
from experiments.e04_scale import (
    DEFAULT_SLICES,
    _synth_shape,
    build_index_from,
    slice_synthetic,
)
from eval.spark_metrics import StageRecorder, write_unified_csv
from pipeline.build_index import ALGOS, IndexResult, params_from_config, read_feature_rdd

__all__ = [
    "DEFAULT_QUERIES",
    "DEFAULT_TOPK",
    "DESCRIPTION",
    "E10_FIELDS",
    "MODES",
    "aggregate_costs",
    "compare_rankings",
    "crossover_summary",
    "materialise_library",
    "pick_query_ids",
    "run_point",
    "summarise",
]

DESCRIPTION = "E10 重排模式对比：broadcast vs join 的成本与交叉点"

#: The two rerank strategies, in the order they are reported.
MODES = ("broadcast", "join")

#: Queries per point.  The rerank cost is linear in the query count, so a handful
#: of queries already exercises the stage; keeping it small is what makes the
#: ladder affordable (each point runs both modes several times).
DEFAULT_QUERIES = 24
DEFAULT_TOPK = 50
DEFAULT_REPEATS = 2

E10_FIELDS = [
    "exp", "source", "label", "algo", "tier", "records", "partitions", "rerank",
    "queries", "topk", "repeats", "median_s", "min_s", "max_s",
    "broadcast_mb", "shuffle_read_bytes", "shuffle_write_bytes", "tasks",
    "identical_topk", "mismatched_queries", "min_topk_overlap", "max_rank_shift",
    "max_score_delta", "faster", "notes",
]

MERGE_KEY = ("exp", "source", "label", "rerank")


# ---------------------------------------------------------------------------
# Pure helpers (no Spark)
# ---------------------------------------------------------------------------


def summarise(samples) -> dict:
    """Median/min/max of one mode's repeats, in seconds."""
    values = sorted(float(value) for value in samples)
    if not values:
        raise ValueError("at least one timing sample is required")
    return {
        "repeats": len(values),
        "median_s": round(statistics.median(values), 2),
        "min_s": round(values[0], 2),
        "max_s": round(values[-1], 2),
    }


def pick_query_ids(prefix: int, records: int, count: int) -> list[int]:
    """``count`` evenly spaced ids inside a contiguous synthetic slice.

    B-8's ids run contiguously from ``SYNTH_ID_PREFIX`` (``position * copies +
    copy``), so a stride picks spread-out images instead of the first few copies
    of the same original -- consecutive ids are siblings and would all return the
    same neighbourhood, which would make the rerank cost unrepresentative.
    """
    if records <= 0 or count <= 0:
        raise ValueError("records and count must be positive")
    count = min(int(count), int(records))
    stride = max(1, int(records) // (count * 2))
    ids = [int(prefix) + position * stride for position in range(count)]
    return [image_id for image_id in ids if image_id < int(prefix) + int(records)]


def compare_rankings(broadcast_rows, join_rows) -> dict:
    """Did both rerank modes return the same answer?

    ``identical_topk`` is the strict test (every query's id list identical);
    ``min_topk_overlap`` and ``max_rank_shift`` say how close a disagreement is.
    A near-tie is expected to swap: broadcast multiplies a float32 row by a
    vector in one matmul, join takes a float32 dot product pair by pair, so two
    candidates whose cosines differ by ~1e-7 can change places (that is exactly
    what ``tests/test_pipeline_local.py::test_both_rerank_modes_agree`` pins).
    ``max_score_delta`` is the largest cosine difference on a shared hit: ~1e-7
    means rounding, anything larger means the modes disagree about the candidates.
    """
    left = {int(row["qid"]): row for row in broadcast_rows}
    right = {int(row["qid"]): row for row in join_rows}
    if set(left) != set(right):
        raise ValueError("两种重排模式的查询集合不一致")
    mismatched = 0
    delta = 0.0
    overlap = 1.0
    shift = 0
    for qid in sorted(left):
        broadcast_ids = [int(value) for value in left[qid]["topk_ids"]]
        join_ids = [int(value) for value in right[qid]["topk_ids"]]
        if broadcast_ids != join_ids:
            mismatched += 1
        shared = set(broadcast_ids) & set(join_ids)
        denominator = max(len(broadcast_ids), len(join_ids), 1)
        overlap = min(overlap, len(shared) / denominator)
        positions = {image_id: index for index, image_id in enumerate(broadcast_ids)}
        for index, image_id in enumerate(join_ids):
            if image_id in positions:
                shift = max(shift, abs(index - positions[image_id]))
        broadcast_scores = dict(zip(broadcast_ids, left[qid]["topk_scores"]))
        for image_id, score in zip(join_ids, right[qid]["topk_scores"]):
            if image_id in broadcast_scores:
                delta = max(delta, abs(float(score) - float(broadcast_scores[image_id])))
    return {
        "identical_topk": mismatched == 0,
        "mismatched_queries": mismatched,
        "min_topk_overlap": round(overlap, 6),
        "max_rank_shift": int(shift),
        "max_score_delta": round(delta, 9),
    }


def aggregate_costs(costs, repeats: int) -> dict:
    """Sum the per-call cost snapshots of one mode back to a per-call figure.

    The interleaved design records one :class:`StageRecorder` snapshot per call
    instead of one per mode, so the mode's cost is ``sum / repeats``.  If any call
    failed to read the REST UI, the whole field is reported as ``None`` rather
    than as a partial sum: a number that silently covers fewer repeats is worse
    than a blank (that is also the rule B-7 itself follows).
    """
    if not costs:
        raise ValueError("at least one cost snapshot is required")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    def total(field: str) -> int | None:
        values = [cost.get(field) for cost in costs]
        if any(value is None for value in values):
            return None
        return int(sum(int(value) for value in values) // int(repeats))

    sources = [cost.get("source") for cost in costs]
    notes = [note for cost in costs for note in (cost.get("notes") or [])]
    return {
        "shuffle_read_bytes": total("shuffle_read_bytes"),
        "shuffle_write_bytes": total("shuffle_write_bytes"),
        "num_tasks": total("num_tasks"),
        "source": "rest" if all(source == "rest" for source in sources) else
                  (next((source for source in sources if source), None)),
        "notes": notes,
    }


def _call(mode, index_result, params, topk, query_ids, features_path, partitions):
    """The ``query_batch`` keyword arguments for one rerank mode."""
    return dict(index_result=index_result, params=params, probe_count=0,
                topk=topk, rerank=mode, chunk=max(1, len(query_ids)),
                query_ids=query_ids, features_path=features_path,
                partitions=partitions)


def crossover_summary(rows) -> dict:
    """``(winner, ratio)`` per library size, and the first point join wins.

    ``ratio = broadcast_median / join_median``: above 1 means join is faster.
    The crossing point is reported as the smallest ``records`` where join wins;
    if join never wins in the measured range the answer is "not in this range",
    which is a result too (and is what the report has to say instead of inventing
    an extrapolation).
    """
    by_point: dict[tuple, dict] = {}
    for row in rows:
        key = (row.get("source"), row.get("label"), row.get("algo"))
        by_point.setdefault(key, {})[row["rerank"]] = row

    points = []
    for (source, label, algo), modes in sorted(by_point.items()):
        if "broadcast" not in modes or "join" not in modes:
            continue
        broadcast, join = modes["broadcast"], modes["join"]
        broadcast_s = float(broadcast["median_s"])
        join_s = float(join["median_s"])
        ratio = (broadcast_s / join_s) if join_s else None
        points.append({
            "source": source,
            "label": label,
            "algo": algo,
            "records": int(broadcast["records"]),
            "broadcast_s": broadcast_s,
            "join_s": join_s,
            "ratio": None if ratio is None else round(ratio, 3),
            "winner": "join" if ratio is not None and ratio > 1.0 else "broadcast",
        })
    points.sort(key=lambda item: item["records"])
    crossing = next((item for item in points if item["winner"] == "join"), None)
    return {
        "points": points,
        "first_join_win": crossing,
        "join_wins_in_range": crossing is not None,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None, help="真实档位（曲线的第一个点）")
    parser.add_argument("--slices", type=int, nargs="+", default=list(DEFAULT_SLICES))
    parser.add_argument("--queries", type=int, default=DEFAULT_QUERIES)
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--extra-partitions", type=int, nargs="*", default=[],
                        help="在 --partition-slice 这个库上再跑这些分区数，"
                             "用来验证“广播按任务数复制”这一机制")
    parser.add_argument("--partition-slice", type=int, default=160_000,
                        help="--extra-partitions 用的合成档记录数")
    parser.add_argument("--synth", type=Path, default=None,
                        help="synth_xl.parquet，默认取 features_dir")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# One library size, both modes against the same index
# ---------------------------------------------------------------------------


def run_point(context, config, params, source, *, label, source_name, tier,
              partitions, query_ids, features_path, topk, repeats) -> list[dict]:
    """Time both rerank modes over one library.  Returns two rows (one per mode).

    ``features_path`` must hold **exactly this point's records**: ``query_batch``
    derives the rerank database from it (``load_database`` for broadcast,
    ``source_rdd`` for join), so pointing it at a bigger parquet would make the
    index and the database disagree -- the first calibration run did exactly that
    and measured a 160k database against a 32k index, which is why the synthetic
    slices are materialised as their own parquet before timing.
    """
    from pipeline.query_batch import query_batch

    cached = source.repartition(partitions).cache()
    records = int(cached.count())
    sample = cached.take(1)
    dim = 0
    if sample:
        import numpy as np

        dim = int(np.asarray(sample[0][1]).size)
    # What the broadcast mode puts on the driver and ships to every task.
    broadcast_bytes = records * dim * 4

    index = build_index_from(context, config, params, cached, partitions)
    index_result = IndexResult(algo=params.algo, tier=tier, params=params, index=index)
    # ``query_batch`` writes one parquet per call; E10 needs the rows in memory,
    # not a file that would overwrite the real tier's query output on every point.
    scratch = Path(tempfile.mkdtemp(prefix="e10-"))
    scratch_config = replace(
        config, paths={**config.paths, "results_root": scratch},
    )

    print(f"  {label:<12} {records:>8,} 条  dim={dim}  {len(query_ids)} 查询  k={topk}  "
          f"广播矩阵 {broadcast_bytes / 1048576:.1f} MB", flush=True)

    timings: dict[str, tuple[list, list, list]] = {mode: ([], [], []) for mode in MODES}
    for mode in MODES:                                     # one warm-up per mode
        query_batch(context, scratch_config, params.algo, tier, **_call(
            mode, index_result, params, topk, query_ids, features_path, partitions))

    # The two modes are **interleaved**, not run in two blocks.  Measuring
    # broadcast for three repeats and then join for three puts any drift of the
    # machine (page cache, GC, the host's load) into whichever mode ran second:
    # two S-real measurements in this project came out as 21.9/31.4 and 35.7/35.0,
    # i.e. a 40% swing in the ratio, which is bigger than the effect E10 is
    # trying to measure.  Alternating b/j/b/j/b/j spreads the drift over both.
    for _ in range(repeats):
        for mode in MODES:
            recorder = StageRecorder(context)
            recorder.start()
            started = time.monotonic()
            result = query_batch(context, scratch_config, params.algo, tier, **_call(
                mode, index_result, params, topk, query_ids, features_path, partitions))
            elapsed = time.monotonic() - started
            cost = recorder.finish()
            samples, costs, _ = timings[mode]
            samples.append(elapsed)
            costs.append(cost)
            timings[mode] = (samples, costs, result.rows)

    index.unpersist()
    cached.unpersist()

    agreement = compare_rankings(timings["broadcast"][2], timings["join"][2])
    broadcast_median = statistics.median(timings["broadcast"][0])
    join_median = statistics.median(timings["join"][0])
    faster = "join" if join_median < broadcast_median else "broadcast"

    rows = []
    for mode in MODES:
        samples, costs, _rows = timings[mode]
        summary = summarise(samples)
        cost = aggregate_costs(costs, repeats)
        per_run = cost["shuffle_write_bytes"]
        read_per_run = cost["shuffle_read_bytes"]
        tasks = cost["num_tasks"]
        print(f"    {mode:<10} 中位 {statistics.median(samples):>7.2f}s"
              + (f"  写 {_mb(per_run)} MB" if per_run is not None else ""), flush=True)
        rows.append({
            "exp": "e10",
            "source": source_name,
            "label": label,
            "algo": params.algo,
            "tier": tier,
            "records": records,
            "partitions": partitions,
            "rerank": mode,
            "queries": len(query_ids),
            "topk": topk,
            **summary,
            "broadcast_mb": round(broadcast_bytes / 1048576, 2),
            "shuffle_read_bytes": read_per_run,
            "shuffle_write_bytes": per_run,
            "tasks": tasks,
            "identical_topk": agreement["identical_topk"],
            "mismatched_queries": agreement["mismatched_queries"],
            "min_topk_overlap": agreement["min_topk_overlap"],
            "max_rank_shift": agreement["max_rank_shift"],
            "max_score_delta": agreement["max_score_delta"],
            "faster": faster,
            "notes": (f"samples={[round(v, 2) for v in samples]}; "
                      f"cost_source={cost['source']}; "
                      f"broadcast_bytes=n*dim*4={broadcast_bytes}; "
                      f"tasks={tasks}; "
                      f"cost_notes={cost['notes']}"),
        })
    return rows


def materialise_library(sliced, directory, label) -> Path:
    """Write one synthetic slice as its own contract-16.2 feature parquet.

    ``query_batch`` reads the rerank database from a parquet path, so a slice of
    the synthetic tier needs a parquet of exactly those records; sharing the full
    160k file would measure a database five times the index (see ``run_point``).
    ``write_synth`` streams through ``toLocalIterator``, so the driver never holds
    the slice.
    """
    from data_prep.synth_features import write_synth

    return write_synth(sliced, Path(directory) / f"{label}.parquet")


def _mb(value) -> str:
    return "-" if value is None else f"{value / 1048576:.1f}"


def main(argv=None) -> int:
    from common.spark_session import create_context
    from pipeline.query_batch import load_query_ids

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    out = Path(args.out) if args.out is not None else config.results_root
    params = params_from_config(config, args.algo)
    model = str(config.feature.get("model", "dinov2"))
    real_path = config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    synth_path = Path(args.synth) if args.synth is not None else (
        config.features_dir / "synth_xl.parquet"
    )
    if not real_path.is_file():
        raise SystemExit(f"缺少真实白化特征 {real_path}")
    if not synth_path.is_file():
        raise SystemExit(f"缺少合成档 {synth_path}（先跑 data_prep.synth_features）")

    copies, synth_records = _synth_shape(config, synth_path)
    real_ids = load_query_ids(config, tier)
    stride = max(1, real_ids.size // (args.queries * 2))
    real_query_ids = [int(value) for value in real_ids[::stride][: args.queries]]

    print(f"=== E10 重排模式对比：{args.algo}，分区 {args.partitions}，"
          f"{args.repeats} 次 × 两种模式 ===")
    print(f"  真实档 {tier}: {real_path.name}（{len(real_query_ids)} 个查询，"
          f"从 {real_ids.size} 个查询里等距抽取）")
    print(f"  合成档: {synth_path.name}（{synth_records:,} 条，每原向量 {copies} 副本）")

    rows: list[dict] = []
    slice_dir = Path(tempfile.mkdtemp(prefix="e10-library-"))
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e10-rerank-{tier}")
    try:
        real_source = read_feature_rdd(context, real_path)
        rows.extend(run_point(
            context, config, params, real_source, label=f"{tier}-real",
            source_name="real", tier=tier, partitions=args.partitions,
            query_ids=real_query_ids, features_path=real_path,
            topk=args.topk, repeats=args.repeats,
        ))

        synth_full = read_feature_rdd(context, synth_path).cache()
        for limit in args.slices:
            if limit > synth_records:
                print(f"  ! 跳过 {limit:,}：合成档只有 {synth_records:,} 条")
                continue
            sliced, aligned = slice_synthetic(synth_full, limit, copies)
            label = f"synth-{aligned // 1000}k"
            library_path = materialise_library(sliced, slice_dir, label)
            rows.extend(run_point(
                context, config, params, sliced, label=label,
                source_name="synth", tier="XL", partitions=args.partitions,
                query_ids=pick_query_ids(SYNTH_ID_PREFIX, aligned, args.queries),
                features_path=library_path, topk=args.topk, repeats=args.repeats,
            ))
            library_path.unlink(missing_ok=True)

        # Mechanism check: at one fixed library size, more partitions means more
        # copies of the broadcast matrix, while join's shuffle stays one pass over
        # the feature table.  This is the axis that makes the crossover a function
        # of (records, tasks) rather than of records alone.
        if args.extra_partitions and args.partition_slice <= synth_records:
            sliced, aligned = slice_synthetic(synth_full, args.partition_slice, copies)
            label = f"synth-{aligned // 1000}k"
            library_path = materialise_library(sliced, slice_dir, label)
            query_ids = pick_query_ids(SYNTH_ID_PREFIX, aligned, args.queries)
            for partitions in args.extra_partitions:
                rows.extend(run_point(
                    context, config, params, sliced,
                    label=f"{label}@P{partitions}", source_name="synth", tier="XL",
                    partitions=partitions, query_ids=query_ids,
                    features_path=library_path, topk=args.topk, repeats=args.repeats,
                ))
            library_path.unlink(missing_ok=True)
        synth_full.unpersist()
    finally:
        context.stop()
        shutil.rmtree(slice_dir, ignore_errors=True)

    csv_path = out / f"e10_rerank_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=MERGE_KEY, fieldnames=E10_FIELDS)
    summary = crossover_summary(rows)

    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）===")
    print(f"  {'点':<12} {'记录数':>9} {'broadcast s':>12} {'join s':>9} "
          f"{'比值':>7} {'更快':>10} {'最小重叠':>9} {'最大位移':>9}")
    for point in summary["points"]:
        subset = [row for row in rows if row["label"] == point["label"]]
        overlap = min((row["min_topk_overlap"] for row in subset), default=1.0)
        shift = max((row["max_rank_shift"] for row in subset), default=0)
        print(f"  {point['label']:<12} {point['records']:>9,} {point['broadcast_s']:>12.2f} "
              f"{point['join_s']:>9.2f} {point['ratio']:>7} {point['winner']:>10} "
              f"{overlap:>9.4f} {shift:>9}")
    if summary["join_wins_in_range"]:
        crossing = summary["first_join_win"]
        print(f"\n  交叉点：{crossing['label']}（{crossing['records']:,} 条）起 join 更快，"
              f"比值 {crossing['ratio']}（= broadcast / join）")
    else:
        print("\n  交叉点：本次测到的最大库上 broadcast 仍然更快——"
              "交叉点在测量范围之外，没有外推。")
    matched = sum(1 for row in rows if row["identical_topk"])
    print(f"  Top-k 一致性：{matched}/{len(rows)} 行两模式完全相同；"
          f"最小重叠 {min((row['min_topk_overlap'] for row in rows), default=1):.4f}、"
          f"最大位次位移 {max((row['max_rank_shift'] for row in rows), default=0)}、"
          f"最大余弦差 {max((row['max_score_delta'] for row in rows), default=0):.2e}"
          "（近并列位次互换属浮点噪声，候选集一致）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
