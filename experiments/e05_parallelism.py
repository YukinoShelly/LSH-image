"""E5: speedup and parallel efficiency across partition count and worker count.

Handbook B-9 asks E5 for "分区 × Worker 的加速比、并行效率、Task 数", and the grid
is fixed: partitions {4, 8, 16, 32} × workers {1, 2}, with

    speedup     S_p = T_1 / T_p
    efficiency  E_p = T_1 / (p * T_p)      (handbook appendix A)

Two design choices this experiment owns, and they matter for whether the curve
means anything:

**The workload is spelled out here, not borrowed from B-3.**  ``build_index``
reads the feature Parquet at whatever partitioning the file happens to have, so
changing ``P`` would only re-partition the shuffle stage and the map stage would
never change -- the partition axis would barely move.  E5 repartitions the source
to ``P`` first, so ``P`` governs *both* the signature pass and the shuffle.

**The worker count is requested through the configuration and then verified.**
``spark.cores.max = 4 * workers`` with ``spark.executor.cores = 4`` gives one
executor per worker on this cluster, because an executor has to fit on a single
worker.  Asking is not the same as getting, so the executor count is read back
from the REST API and recorded next to the numbers it explains.

Two families, because one of them is a control
------------------------------------------------
Run on SimHash the curve is useless: 4.1 M index records and about 10 GFLOP of
signature work finish in 4.8 s, so task scheduling and Python-worker
serialisation dominate, the one-worker time *rises* with the partition count
(4.82 s at P=4 to 7.75 s at P=32) and two workers buy at most 1.13x.  That is a
real property of the S tier, not a broken measurement -- and it is why the
project's default is ``partitions: 8`` and not 32.

MinHash is the same pipeline with a genuinely compute-heavy signature (128
hashes over a ~1000-element multiset), which takes ~28 s at P=4 on one worker.
Run on MinHash the same cluster shows the speedup the handbook asks about.  Both
families stay in the same CSV; ``speedup`` and ``efficiency`` are computed per
``(algo, tier, partitions)`` so neither becomes the other's baseline.

Timing is noisy on a shared VM, so every (partitions, workers) point is measured
``--repeats`` times after a discarded warm-up and reported as a median with its
min/max -- the same reason E3 quotes a range for time and a single value for
accuracy.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path
import time

from common.config import load_config
from eval.spark_metrics import StageRecorder, executor_count, write_unified_csv
from pipeline.build_index import (
    ALGOS,
    BATCH_SIZE,
    key_pairs,
    params_from_config,
    partition_index,
    read_feature_rdd,
)

__all__ = [
    "DESCRIPTION",
    "E05_FIELDS",
    "DEFAULT_PARTITIONS",
    "DEFAULT_WORKERS",
    "measure_once",
    "summarise",
    "annotate_speedup",
]

DESCRIPTION = "E5 并行度：分区 × Worker 的加速比、并行效率与 Task 数"

#: Handbook B-9's grid.
DEFAULT_PARTITIONS = (4, 8, 16, 32)
DEFAULT_WORKERS = (1, 2)

E05_FIELDS = [
    "exp", "algo", "tier", "partitions", "workers", "executors", "repeats",
    "median_s", "min_s", "max_s", "speedup", "efficiency",
    "tasks", "records", "shuffle_read_bytes", "shuffle_write_bytes", "notes",
]

MERGE_KEY = ("exp", "algo", "tier", "partitions", "workers")

#: Cores per executor on this cluster; two workers of four cores each.
EXECUTOR_CORES = 4


def measure_once(context, params, features_path, partitions, batch_size=BATCH_SIZE):
    """One timed run: signature pass over ``P`` partitions, then a shuffle to ``P``.

    Returns ``(elapsed_s, records)``.  The cache is primed *before* the clock
    starts so the measurement is the signature pass plus the shuffle, not the
    Parquet read, and both RDDs are released afterwards so the next repeat starts
    from the same state.
    """
    source = read_feature_rdd(context, features_path).repartition(partitions).cache()
    source.count()                                  # prime: not part of the timing

    started = time.time()
    pairs = key_pairs(source, params, batch_size=batch_size)
    index = partition_index(pairs, partitions)
    records = int(index.count())
    elapsed = time.time() - started

    index.unpersist()
    source.unpersist()
    return elapsed, records


def cpu_probe(mode: str, processes: int, seconds: float = 3.0) -> float:
    """Wall time for ``processes`` independent CPU workers, no Spark involved.

    This is the control for the whole experiment.  The MinHash speedup came out
    at 1.12x, which looks like a broken cluster until you ask whether the *work*
    can use eight cores at all.  Two shapes are measured:

    * ``reg`` -- pure integer arithmetic in registers, no memory traffic;
    * ``mem`` -- the access pattern MinHash's signature actually has: int64
      numpy temporaries over a few thousand elements.

    On this VM ``reg`` scales 8x while ``mem`` saturates around four processes.
    The ratio of throughput between 4 and 8 processes predicts 1.11x, which is
    what E5 then measured.  The ceiling is memory bandwidth, not core count.
    """
    child = """
import sys, time
import numpy as np
mode, budget = sys.argv[1], float(sys.argv[2])
started = time.time()
total = 0
if mode == "reg":
    while time.time() - started < budget:
        for index in range(200000):
            total += index * index
else:
    rng = np.random.default_rng(0)
    array = rng.integers(1, 1 << 60, size=4096, dtype=np.int64)
    multipliers = rng.integers(1, 1 << 31, size=128, dtype=np.int64)
    while time.time() - started < budget:
        for _ in range(4000):
            total += int((multipliers[:, None] * array[None, :]).sum())
print(total)
"""
    import subprocess
    import sys

    started = time.time()
    children = [
        subprocess.Popen([sys.executable, "-c", child, mode, str(seconds)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(processes)
    ]
    for child_process in children:
        child_process.wait()
    return time.time() - started


def summarise(samples) -> dict:
    values = sorted(float(value) for value in samples)
    return {
        "repeats": len(values),
        "median_s": round(statistics.median(values), 2),
        "min_s": round(values[0], 2),
        "max_s": round(values[-1], 2),
    }


def annotate_speedup(rows) -> None:
    """Fill ``speedup`` and ``efficiency`` in place against the one-worker run.

    Efficiency is the handbook appendix A definition ``E_p = T_1 / (p * T_p)``;
    the one-worker row is its own baseline, so it reports ``1.0`` rather than
    being left blank.
    """
    baseline = {}
    for row in rows:
        if int(row["workers"]) == 1:
            baseline[(row["algo"], row["tier"], int(row["partitions"]))] = row["median_s"]
    for row in rows:
        reference = baseline.get((row["algo"], row["tier"], int(row["partitions"])))
        if not reference:
            continue
        workers = int(row["workers"])
        speedup = reference / row["median_s"] if row["median_s"] else 0.0
        row["speedup"] = round(speedup, 3)
        row["efficiency"] = round(speedup / workers, 3)


def run_cpu_probe(out: Path, processes, seconds: float = 3.0) -> Path:
    """Measure how far the VM scales for register-bound and memory-bound work."""
    rows = []
    for mode in ("reg", "mem"):
        single = cpu_probe(mode, 1, seconds)
        for count in processes:
            wall = single if count == 1 else cpu_probe(mode, count, seconds)
            # Throughput scaling: how much *total* work per second the machine
            # delivers with n processes, relative to one.  Reporting wall time
            # alone would make reg's perfect scaling look like no scaling at all
            # (3.15 s -> 3.30 s), since all n jobs finish together either way.
            scaling = count * single / wall
            rows.append({
                "mode": mode,
                "processes": int(count),
                "wall_s": round(wall, 2),
                "throughput": round(count / wall, 4),
                "scaling": round(scaling, 3),
            })
            print(f"  {mode}  n={count:<2} 墙钟 {wall:6.2f}s  吞吐扩展 {scaling:.2f}x",
                  flush=True)
    path = out / "e05_cpu_probe.csv"
    write_unified_csv(path, rows, key=("mode", "processes"),
                      fieldnames=["mode", "processes", "wall_s", "throughput", "scaling"])
    print(f"  -> {path}")
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--algo", default="simhash", choices=ALGOS)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--partitions", type=int, nargs="+",
                        default=list(DEFAULT_PARTITIONS))
    parser.add_argument("--workers", type=int, nargs="+", default=list(DEFAULT_WORKERS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--master", default=None)
    parser.add_argument("--cpu-probe", action="store_true",
                        help="只测这台机器的裸并行扩展性（不用 Spark），结果写 e05_cpu_probe.csv")
    parser.add_argument("--probe-processes", type=int, nargs="+", default=[1, 2, 4, 8])
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    out = Path(args.out) if args.out is not None else config.results_root
    if args.cpu_probe:
        print("=== E5 裸并行扩展性探针（不用 Spark）===")
        run_cpu_probe(out, args.probe_processes)
        return 0
    params = params_from_config(config, args.algo)
    model = str(config.feature.get("model", "dinov2"))
    features_path = Path(args.features) if args.features is not None else (
        config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    )
    if not features_path.is_file():
        raise SystemExit(f"缺少白化特征 {features_path}")

    print(f"=== E5 并行度：{args.algo} / {tier} ===")
    print(f"  分区 {args.partitions} × Worker {args.workers}，每组 {args.repeats} 次")

    rows: list[dict] = []
    for workers in args.workers:
        overrides = {
            "spark.cores.max": workers * EXECUTOR_CORES,
            "spark.executor.cores": EXECUTOR_CORES,
        }
        context = create_context(config, master=args.master, overrides=overrides,
                                 app_name=f"e05-parallelism-{workers}w")
        try:
            measure_once(context, params, features_path, args.partitions[0])
            actual = _executors(context)
            print(f"  --- {workers} 个 Worker：cores.max={overrides['spark.cores.max']}，"
                  f"实际 executor {actual} 个 ---", flush=True)
            for partitions in args.partitions:
                recorder = StageRecorder(context)
                recorder.start()
                samples = []
                records = 0
                for _ in range(args.repeats):
                    elapsed, records = measure_once(
                        context, params, features_path, partitions)
                    samples.append(elapsed)
                cost = recorder.finish()
                summary = summarise(samples)
                # The recorder spans all repeats; report per-run values so the
                # columns stay comparable with E3/E8 instead of being 3x larger.
                per_run_tasks = (cost["num_tasks"] // args.repeats
                                 if cost["num_tasks"] is not None else None)
                per_run_write = (cost["shuffle_write_bytes"] // args.repeats
                                 if cost["shuffle_write_bytes"] is not None else None)
                per_run_read = (cost["shuffle_read_bytes"] // args.repeats
                                if cost["shuffle_read_bytes"] is not None else None)
                row = {
                    "exp": "e05", "algo": args.algo, "tier": tier,
                    "partitions": partitions, "workers": workers, "executors": actual,
                    "tasks": per_run_tasks,
                    "records": records,
                    "shuffle_read_bytes": per_run_read,
                    "shuffle_write_bytes": per_run_write,
                    "notes": f"samples={[round(value, 2) for value in samples]}; "
                             f"cost_source={cost['source']}",
                    **summary,
                }
                rows.append(row)
                print(f"    P={partitions:<3} 中位 {summary['median_s']:>7.2f}s "
                      f"（{summary['min_s']:.2f}–{summary['max_s']:.2f}）"
                      f"  tasks {per_run_tasks}"
                      f"  写 {_mb(per_run_write)}", flush=True)
        finally:
            context.stop()

    annotate_speedup(rows)
    csv_path = out / f"e05_parallelism_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=MERGE_KEY, fieldnames=E05_FIELDS)

    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）===")
    print(f"  {'P':>4} {'workers':>7} {'exec':>5} {'median s':>9} {'speedup':>8} "
          f"{'efficiency':>10} {'tasks':>7}")
    for row in rows:
        print(f"  {row['partitions']:>4} {row['workers']:>7} {row['executors']:>5} "
              f"{row['median_s']:>9.2f} {row['speedup']:>8.3f} {row['efficiency']:>10.3f} "
              f"{row['tasks']:>7}")
    return 0


def _executors(context) -> int:
    try:
        return executor_count(context)
    except Exception as exc:                        # pragma: no cover - UI missing
        print(f"    （读不到 executor 数：{exc}）")
        return -1


def _mb(value) -> str:
    return "-" if value is None else f"{value / 1048576:.1f} MB"


if __name__ == "__main__":
    raise SystemExit(main())
