"""E4: how index-building cost and shuffle bytes scale from S to XL.

Handbook B-9 asks E4 for "S→M→L→XL 运行成本与 Shuffle 字节曲线".  The handbook's
ladder is S (35k) -> M (60k) -> L (180k) -> XL (10^6 synthetic), but this
project only has the S tier and the synthetic XL tier: M and L need MIRFLICKR and
COCO, which were never downloaded.  So the ladder here is

    S (real, 32,098)  +  synth slices at 32k / 64k / 96k / 128k / 160k

The real S tier is kept as its **own** point rather than replaced by the 32k
synthetic slice, because the two together answer the question that matters: do
the synthetic points behave like real ones?  If `S (real)` and `synth-32k` land
in the same place, the curve is representative and E4 can be quoted; if they
diverge, the perturbation has changed the bucket distribution and any cost number
on the synthetic ladder has to carry that caveat.

Why slices of one tier and not one tier per size
------------------------------------------------
The generator's ids are contiguous from ``SYNTH_ID_PREFIX``, five per original,
so ``id < prefix + limit`` selects exactly the first ``limit`` records -- whole
originals, in the same order.  Slicing one generated tier means the smaller
points are strict subsets of the larger ones: the curve isolates *scale* and not
a change of random seed between points.  The limit is rounded down to a multiple
of the copy count so no original is half-included.

The workload is the index build (B-3 with the project's default SimHash geometry),
because for SimHash the shuffle term is ``n * bands`` records and that is the term
that dominates as n grows.  Cost comes from B-7, three repeats after a warming
run, reported as a median.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from common.config import load_config
from data_prep.synth_features import SYNTH_ID_PREFIX
from eval.spark_metrics import StageRecorder, write_unified_csv
from pipeline.build_index import (
    ALGOS,
    params_from_config,
    read_feature_rdd,
)

__all__ = [
    "DEFAULT_SLICES",
    "DESCRIPTION",
    "E04_FIELDS",
    "slice_synthetic",
    "measure_index",
    "summarise",
]

DESCRIPTION = "E4 规模曲线：S→XL 的运行成本与 Shuffle 字节"

#: Synthetic ladder points, in records.  S itself is added separately as the
#: real-data reference.
DEFAULT_SLICES = (32_000, 64_000, 96_000, 128_000, 160_000)

E04_FIELDS = [
    "exp", "source", "label", "algo", "tier", "records", "partitions", "repeats",
    "median_s", "min_s", "max_s", "records_per_s",
    "shuffle_read_bytes", "shuffle_write_bytes", "bytes_per_record", "tasks",
    "notes",
]

MERGE_KEY = ("exp", "source", "label", "algo")


def slice_cutoff(limit: int, copies: int = 5) -> tuple[int, int]:
    """``(records kept, id cutoff)`` for a prefix of the synthetic tier.

    The generator's ids are ``SYNTH_ID_PREFIX + position * copies + copy``, so
    they run contiguously from the prefix and a plain ``id < cutoff`` selects
    exactly the first ``limit`` records.  Rounding down to a multiple of the copy
    count keeps whole originals in and leaves none half-included.
    """
    aligned = (int(limit) // int(copies)) * int(copies)
    return aligned, SYNTH_ID_PREFIX + aligned


def slice_synthetic(source, limit: int, copies: int = 5):
    """Keep the first ``limit`` synthetic records, rounded down to whole originals."""
    aligned, cutoff = slice_cutoff(limit, copies)
    return source.filter(lambda pair: int(pair[0]) < cutoff), aligned


def build_index_from(context, config, params, source, partitions):
    """B-3's key_pairs + partition_index over an already-cached source RDD."""
    from pipeline.build_index import key_pairs, partition_index

    pairs = key_pairs(source, params)
    return partition_index(pairs, partitions)


def summarise(samples) -> dict:
    values = sorted(float(value) for value in samples)
    return {
        "repeats": len(values),
        "median_s": round(statistics.median(values), 2),
        "min_s": round(values[0], 2),
        "max_s": round(values[-1], 2),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None, help="真实档位（曲线的第一个点）")
    parser.add_argument("--slices", type=int, nargs="+", default=list(DEFAULT_SLICES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--synth", type=Path, default=None,
                        help="synth_xl.parquet，默认取 features_dir")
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
    print(f"=== E4 规模曲线：{args.algo}，分区 {args.partitions}，{args.repeats} 次 ===")
    print(f"  真实档 {tier}: {real_path.name}")
    print(f"  合成档: {synth_path.name}（{synth_records:,} 条，每原向量 {copies} 副本）")

    rows: list[dict] = []
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e04-scale-{tier}")
    try:
        real_source = read_feature_rdd(context, real_path)
        rows.append(_run_point(context, config, params, real_source,
                               label=f"{tier}-real", source_name="real",
                               tier=tier, partitions=args.partitions,
                               repeats=args.repeats, recorder_note=""))

        synth_full = read_feature_rdd(context, synth_path).cache()
        for limit in args.slices:
            if limit > synth_records:
                print(f"  ! 跳过 {limit:,}：合成档只有 {synth_records:,} 条")
                continue
            sliced, aligned = slice_synthetic(synth_full, limit, copies)
            rows.append(_run_point(
                context, config, params, sliced, label=f"synth-{aligned // 1000}k",
                source_name="synth", tier="XL", partitions=args.partitions,
                repeats=args.repeats, recorder_note=""))
        synth_full.unpersist()
    finally:
        context.stop()

    csv_path = out / f"e04_scale_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=MERGE_KEY, fieldnames=E04_FIELDS)

    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）===")
    print(f"  {'点':<14} {'记录数':>9} {'中位 s':>8} {'条/s':>10} {'写 MB':>8} "
          f"{'B/条':>7} {'tasks':>7}")
    for row in rows:
        print(f"  {row['label']:<14} {row['records']:>9,} {row['median_s']:>8.2f} "
              f"{row['records_per_s']:>10,.0f} "
              f"{_mb(row['shuffle_write_bytes']):>8} {row['bytes_per_record']:>7.1f} "
              f"{row['tasks']:>7}")
    return 0


def _run_point(context, config, params, source, *, label, source_name, tier,
               partitions, repeats, recorder_note) -> dict:
    # Repartition before timing.  The Parquet reader hands back one partition per
    # row group, and those are wildly unbalanced: on the 160k point the index-build
    # stage's eight tasks ran 159 ms to 21,106 ms, a 130x spread, so the wall clock
    # was the slowest task rather than the sum over cores.  ``repartition`` makes
    # every task the same size, which is the only way the curve measures scale.
    cached = source.repartition(partitions).cache()
    records = int(cached.count())
    # Warm-up, discarded: same shape as the measured runs.
    warm = build_index_from(context, config, params, cached, partitions)
    warm.unpersist()
    del warm

    recorder = StageRecorder(context)
    recorder.start()
    samples = []
    for _ in range(repeats):
        started = time.time()
        built = build_index_from(context, config, params, cached, partitions)
        samples.append(time.time() - started)
        built.unpersist()
    cost = recorder.finish()
    cached.unpersist()

    summary = summarise(samples)
    write_bytes = cost["shuffle_write_bytes"]
    per_run = (write_bytes // repeats if write_bytes is not None else None)
    tasks = cost["num_tasks"] // repeats if cost["num_tasks"] is not None else None
    print(f"    {label:<14} {records:>9,} 条  中位 {summary['median_s']:>7.2f}s"
          + (f"  写 {_mb(per_run)}" if per_run is not None else ""), flush=True)

    return {
        "exp": "e04",
        "source": source_name,
        "label": label,
        "algo": params.algo,
        "tier": tier,
        "records": records,
        "partitions": partitions,
        **summary,
        "records_per_s": round(records / summary["median_s"], 1) if summary["median_s"] else None,
        "shuffle_read_bytes": (cost["shuffle_read_bytes"] // repeats
                               if cost["shuffle_read_bytes"] is not None else None),
        "shuffle_write_bytes": per_run,
        "bytes_per_record": (round(per_run / records, 2)
                             if per_run is not None and records else None),
        "tasks": tasks,
        "notes": (f"samples={[round(v, 2) for v in samples]}; "
                  f"cost_source={cost['source']}{recorder_note}"),
    }


def _synth_shape(config, synth_path: Path) -> tuple[int, int]:
    """Copy count and record count of the synthetic tier, from its B-8 report.

    Without the report the slices still run -- the guard against slicing past the
    end of the tier is simply skipped rather than refusing to work.
    """
    report = config.results_root / "synth_xl_report.json"
    if report.is_file():
        payload = json.loads(report.read_text(encoding="utf-8"))
        return int(payload.get("copies", 5)), int(payload.get("records", 0))
    return 5, 10**9


def _mb(value) -> str:
    return "-" if value is None else f"{value / 1048576:.1f}"


if __name__ == "__main__":
    raise SystemExit(main())
