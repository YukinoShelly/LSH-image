"""E12: the same bucket building in MapReduce, to price it against Spark.

Handbook B-9 asks E12 for "Spark vs MapReduce 成本与 IO", and the narrative in
handbook 8.9 is that LSH bucket building *is* an inverted index: the key is the
band key, the posting list is the image id list, so the course's Experiment 1
``InvertedIndex`` only needs its mapper to emit ``<bandKey, imgId>``.  That
rewrite lives next to this file::

    experiments/mapreduce/src/com/example/bandindex/
        BandIndex.java            driver (counters printed as E12_COUNTER lines)
        BandIndexMapper.java      Text -> (LongWritable bandKey, LongWritable id)
        BandIndexReducer.java     posting list "bandKey<TAB>id1,id2,..."
    experiments/mapreduce/build.sh   JDK 8 + hadoop-1.2.1 compile

What is compared, and how fairly
--------------------------------
Both engines get **the same input**: the ``(band_key, id)`` pairs that B-3
produces for the tier (S tier: 32,098 images x 128 bands = 4,108,544 pairs),
serialised once as ``bandKey<TAB>imageId`` text.  Neither engine re-signs
anything -- signing is A's ``lsh/`` package and E12 is about the shuffle.  So
this isolates exactly the question E12 asks: what does it cost to turn the same
key/value stream into an inverted index?

Both jobs do one shuffle and write one posting list per bucket:

===============  ======================================  ==========================
step             Spark (``partitionBy``)                 MapReduce
===============  ======================================  ==========================
read             local text files (8 part files)          HDFS block files
shuffle          ``partitionBy(P)`` + per-partition group  map-side sort + shuffle
write            ``saveAsTextFile``                       HDFS output
cost source      B-7 ``StageRecorder`` (REST)             job counters + wall clock
===============  ======================================  ==========================

Known asymmetries, stated instead of hidden:

* **IO path**: Spark reads the local files it just wrote (``file://``), Hadoop
  reads HDFS.  That is not a like-for-like disk stack, and it is why both
  engines' byte figures are reported as measured rather than compared directly.
* **Concurrency**: Spark runs 2 Workers x 4 cores; the MR1 cluster here is one
  TaskTracker with 2 slots.  ``Launched map tasks`` is reported so the reader can
  see it; the comparison is about per-record engine overhead, not equal
  parallelism.
* **Versions**: MR1 (hadoop 1.2.1) beside Spark 3.5.10 -- 13 years apart.  That
  distance *is* part of the result.

The outputs of the two engines are read back and compared bucket by bucket
(``compare_outputs``): different posting lists would mean the comparison is
between different jobs.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

from common.config import load_config
from eval.spark_metrics import StageRecorder, write_unified_csv
from pipeline.build_index import params_from_config, read_feature_rdd

__all__ = [
    "DESCRIPTION",
    "E12_FIELDS",
    "MR_JAR",
    "compare_outputs",
    "parse_mapreduce_output",
    "posting_lists",
    "prepare_pairs",
    "run_mapreduce",
    "summarise",
]

DESCRIPTION = "E12 MapReduce 对照：同一份 (band_key, id) 输入，Spark 与 Hadoop 建桶的成本与 IO"

MR_DIR = Path(__file__).resolve().parent / "mapreduce"
MR_JAR = MR_DIR / "band-index.jar"
MR_MAIN = "com.example.bandindex.BandIndex"
JAVA8_HOME = Path("/usr/lib/jvm/java-8-openjdk-amd64")
HADOOP_HOME = Path("/usr/local/hadoop-1.2.1")
HDFS_INPUT = "/e12/input"
HDFS_OUTPUT = "/e12/output"

DEFAULT_REPEATS = 2
DEFAULT_REDUCERS = 2

E12_FIELDS = [
    "exp", "engine", "tier", "algo", "input_pairs", "input_mb", "parallelism",
    "repeats", "median_s", "min_s", "max_s", "shuffle_write_bytes",
    "shuffle_read_bytes", "reduce_shuffle_bytes", "map_output_bytes",
    "hdfs_read_bytes", "hdfs_write_bytes", "tasks", "cpu_ms", "gc_ms",
    "spilled_records", "buckets", "notes",
]

MERGE_KEY = ("exp", "engine", "tier")


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def summarise(samples) -> dict:
    """Median/min/max of the repeats, in seconds."""
    values = sorted(float(value) for value in samples)
    if not values:
        raise ValueError("at least one timing sample is required")
    return {
        "repeats": len(values),
        "median_s": round(statistics.median(values), 2),
        "min_s": round(values[0], 2),
        "max_s": round(values[-1], 2),
    }


def parse_mapreduce_output(text: str) -> dict:
    """Pull timings and counters out of the ``hadoop jar`` console log.

    ``BandIndex`` prints machine-readable lines (``E12_RESULT elapsed_ms=...`` and
    ``E12_COUNTER <group>.<name>=<value>``, one per counter in every group) and the
    JobClient prints ``Launched map tasks=N`` / ``Launched reduce tasks=N``.
    Parsing text instead of linking against Hadoop's job-history classes keeps the
    Python side free of a Hadoop 1.2.1 dependency -- the numbers are exactly what
    the job reported.

    Counters are stored under both their full ``group.name`` key and the short
    ``name`` (Hadoop 1.2.1 keeps task counters under legacy group names such as
    ``org.apache.hadoop.mapred.Task$Counter``, so a fixed group list silently reads
    zeroes).
    """
    counters: dict[str, int] = {}
    for full, value in re.findall(r"E12_COUNTER\s+(\S+?)=(-?\d+)", text):
        counters[full] = int(value)
        short = full.rsplit(".", 1)[-1]
        counters.setdefault(short, int(value))
    result = {"counters": counters}
    elapsed = re.search(r"E12_RESULT\s+elapsed_ms=(\d+)", text)
    if elapsed:
        result["elapsed_ms"] = int(elapsed.group(1))
    for key, pattern in (("map_tasks", r"Launched map tasks=(\d+)"),
                         ("reduce_tasks", r"Launched reduce tasks=(\d+)")):
        found = re.search(pattern, text)
        if found:
            result[key] = int(found.group(1))
    return result


def posting_lists(lines) -> dict[int, list[int]]:
    """``{band_key: [id, ...]}`` from ``bandKey<TAB>id1,id2,...`` lines.

    A repeated key **extends** its list instead of overwriting it: both engines
    should emit each bucket exactly once, and silently dropping a second line for
    the same bucket would hide a broken job behind a passing comparison.
    """
    buckets: dict[int, list[int]] = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        key, _, rest = line.partition("\t")
        if not rest:
            continue
        members = [int(value) for value in rest.split(",") if value]
        buckets.setdefault(int(key), []).extend(members)
    return buckets


def compare_outputs(left: dict[int, list[int]], right: dict[int, list[int]]) -> dict:
    """Are the two engines' bucket tables the same table?"""
    left_keys, right_keys = set(left), set(right)
    shared = left_keys & right_keys
    differing = [key for key in shared if left[key] != right[key]]
    pairs_left = sum(len(values) for values in left.values())
    pairs_right = sum(len(values) for values in right.values())
    return {
        "identical": not differing and left_keys == right_keys,
        "buckets_left": len(left),
        "buckets_right": len(right),
        "only_left": len(left_keys - right_keys),
        "only_right": len(right_keys - left_keys),
        "differing_buckets": len(differing),
        "pairs_left": pairs_left,
        "pairs_right": pairs_right,
        "max_bucket_left": max((len(v) for v in left.values()), default=0),
        "max_bucket_right": max((len(v) for v in right.values()), default=0),
        "example_difference": differing[:3],
    }


# ---------------------------------------------------------------------------
# Input: the same (band_key, id) stream for both engines
# ---------------------------------------------------------------------------


def prepare_pairs(context, config, tier: str, out_dir: Path, partitions: int) -> dict:
    """Write B-3's ``(band_key, id)`` pairs as ``bandKey<TAB>imageId`` text.

    The pairs are the same ones ``pipeline/build_index.py`` builds; E12 only
    re-serialises them as text so Hadoop can read them.  Spark writes them with
    ``saveAsTextFile``, which also gives MR its input splits for free (one file
    per partition).
    """
    from pipeline.build_index import key_pairs

    params = params_from_config(config, "simhash")
    model = str(config.feature.get("model", "dinov2"))
    features = config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    if not features.is_file():
        raise SystemExit(f"缺少白化特征 {features}")
    source = read_feature_rdd(context, features).repartition(partitions).cache()
    lines = key_pairs(source, params).map(lambda pair: f"{int(pair[0])}\t{int(pair[1])}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    lines.saveAsTextFile(str(out_dir))
    pairs = int(lines.count())
    source.unpersist()
    total_bytes = sum(path.stat().st_size for path in out_dir.glob("part-*"))
    files = sorted(out_dir.glob("part-*"))
    return {"directory": out_dir, "pairs": pairs, "files": len(files),
            "bytes": total_bytes, "params": params}


# ---------------------------------------------------------------------------
# Spark side: one shuffle into posting lists
# ---------------------------------------------------------------------------


def spark_buckets(context, input_dir: Path, output_dir: Path, partitions: int,
                  repeats: int) -> dict:
    """Spark equivalent of the MR job: shuffle pairs by key, emit posting lists."""
    def group(items):
        buckets: dict[int, list[int]] = {}
        for key, image_id in items:
            buckets.setdefault(int(key), []).append(int(image_id))
        for key in sorted(buckets):
            members = sorted(buckets[key])
            yield f"{key}\t" + ",".join(str(value) for value in members)

    def load():
        return context.textFile(str(input_dir), partitions).map(
            lambda line: tuple(int(part) for part in line.split("\t")[:2]))

    pairs = load().cache()
    warm = pairs.partitionBy(partitions).mapPartitions(group)
    discard = output_dir.with_name(f"{output_dir.name}-discard")
    if discard.exists():
        shutil.rmtree(discard)
    warm.saveAsTextFile(str(discard))                 # warm-up, discarded
    pairs.unpersist()

    recorder = StageRecorder(context)
    recorder.start()
    samples: list[float] = []
    for _ in range(repeats):
        if discard.exists():
            shutil.rmtree(discard)
        working = load().cache()
        started = time.monotonic()
        working.partitionBy(partitions).mapPartitions(group).saveAsTextFile(str(discard))
        samples.append(time.monotonic() - started)
        working.unpersist()
    cost = recorder.finish()

    # One untimed write for the bucket-by-bucket comparison with Hadoop's output.
    if output_dir.exists():
        shutil.rmtree(output_dir)
    final = load().cache()
    final.partitionBy(partitions).mapPartitions(group).saveAsTextFile(str(output_dir))
    final.unpersist()
    if discard.exists():
        shutil.rmtree(discard)
    return {"samples": samples, "cost": cost}


# ---------------------------------------------------------------------------
# Hadoop side
# ---------------------------------------------------------------------------


def _hadoop_env() -> dict:
    env = dict(os.environ)
    env["JAVA_HOME"] = str(JAVA8_HOME)
    env["HADOOP_HOME"] = str(HADOOP_HOME)
    env["HADOOP_CONF_DIR"] = str(HADOOP_HOME / "conf")
    env["PATH"] = f"{JAVA8_HOME / 'bin'}:{HADOOP_HOME / 'bin'}:{env.get('PATH', '')}"
    return env


def _hadoop(*args, timeout: int = 3600) -> subprocess.CompletedProcess:
    command = [str(HADOOP_HOME / "bin" / "hadoop"), *args]
    return subprocess.run(command, env=_hadoop_env(), capture_output=True, text=True,
                          timeout=timeout)


def upload_to_hdfs(local_dir: Path, hdfs_path: str) -> None:
    """Replace ``hdfs_path`` with the contents of ``local_dir``."""
    _hadoop("fs", "-rmr", hdfs_path)
    listing = _hadoop("fs", "-mkdir", hdfs_path)
    if listing.returncode != 0:
        raise SystemExit(f"hdfs mkdir 失败: {listing.stderr[-400:]}")
    for path in sorted(local_dir.glob("part-*")):
        put = _hadoop("fs", "-put", str(path), f"{hdfs_path}/{path.name}")
        if put.returncode != 0:
            raise SystemExit(f"hdfs put 失败: {put.stderr[-400:]}")


def run_mapreduce(reducers: int, timeout: int = 3600) -> dict:
    """Run ``hadoop jar band-index.jar <hdfs in> <hdfs out>`` and parse its log."""
    if not MR_JAR.is_file():
        raise SystemExit(
            f"缺少 {MR_JAR}（先跑 experiments/mapreduce/build.sh，需要 JDK 8 与 hadoop-1.2.1）")
    command = [str(HADOOP_HOME / "bin" / "hadoop"), "jar", str(MR_JAR), MR_MAIN,
               HDFS_INPUT, HDFS_OUTPUT, str(int(reducers))]
    remote = _hadoop("fs", "-rmr", HDFS_OUTPUT)
    if remote.returncode != 0 and "No such file or directory" not in remote.stderr:
        raise SystemExit(f"清理 HDFS 输出失败: {remote.stderr[-400:]}")
    started = time.monotonic()
    completed = subprocess.run(command, env=_hadoop_env(), capture_output=True,
                               text=True, timeout=timeout)
    wall = time.monotonic() - started
    log = (completed.stdout or "") + (completed.stderr or "")
    parsed = parse_mapreduce_output(log)
    parsed["returncode"] = completed.returncode
    parsed["wall_s"] = wall
    parsed["log_tail"] = log[-1500:]
    return parsed


def fetch_hdfs_output() -> str:
    completed = _hadoop("fs", "-cat", f"{HDFS_OUTPUT}/part-*")
    if completed.returncode != 0:
        raise SystemExit(f"读取 HDFS 输出失败: {completed.stderr[-400:]}")
    return completed.stdout


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--reducers", type=int, default=DEFAULT_REDUCERS)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--prepare-only", action="store_true",
                        help="只生成 TSV 输入并上传到 HDFS")
    parser.add_argument("--skip-upload", action="store_true",
                        help="输入已在 HDFS /e12/input 时跳过上传")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    out = Path(args.out) if args.out is not None else config.results_root
    scratch = Path(tempfile.mkdtemp(prefix="e12-"))
    input_dir = config.results_root / "e12_input"
    spark_out = scratch / "spark-buckets"

    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e12-mapreduce-{tier}")
    try:
        print(f"=== E12 MapReduce 对照：{tier} 档，分区 {args.partitions}，"
              f"{args.repeats} 次 ===")
        print(f"  1) 生成 (band_key, id) TSV …", flush=True)
        prepared = prepare_pairs(context, config, tier, input_dir, args.partitions)
        input_mb = prepared["bytes"] / 1e6
        print(f"     {prepared['pairs']:,} 对 / {prepared['files']} 个分片 / "
              f"{input_mb:.1f} MB", flush=True)
        if args.prepare_only:
            if not args.skip_upload:
                upload_to_hdfs(input_dir, HDFS_INPUT)
            return 0
        if not args.skip_upload:
            print("  2) 上传到 HDFS …", flush=True)
            upload_to_hdfs(input_dir, HDFS_INPUT)

        print("  3) Spark 侧：partitionBy + posting list …", flush=True)
        spark = spark_buckets(context, input_dir, spark_out, args.partitions, args.repeats)
        spark_summary = summarise(spark["samples"])
        print(f"     Spark 中位 {spark_summary['median_s']:.2f}s "
              f"（写 {spark['cost']['shuffle_write_bytes'] / 1e6:.1f} MB）", flush=True)
        spark_buckets_map = posting_lists(
            line for path in sorted(spark_out.glob("part-*"))
            for line in path.read_text(encoding="utf-8").splitlines())
    finally:
        context.stop()

    print(f"  4) Hadoop 1.2.1：{args.reducers} 个 Reducer …", flush=True)
    mr = run_mapreduce(args.reducers, timeout=3600)
    if mr["returncode"] != 0 or mr.get("elapsed_ms") is None:
        print(mr["log_tail"])
        raise SystemExit(f"MapReduce 作业失败（returncode={mr['returncode']}）")
    counters = mr["counters"]
    mr_seconds = mr["elapsed_ms"] / 1000.0
    print(f"     完成：{mr_seconds:.1f}s（JobClient 侧记录，命中率另计；"
          f"脚本墙钟 {mr['wall_s']:.1f}s）", flush=True)
    mr_buckets = posting_lists(fetch_hdfs_output().splitlines())

    agreement = compare_outputs(spark_buckets_map, mr_buckets)
    print(f"  5) 两个引擎的桶表一致：{agreement['identical']}"
          f"（桶 {agreement['buckets_left']:,} / {agreement['buckets_right']:,}，"
          f"对 {agreement['pairs_left']:,} / {agreement['pairs_right']:,}，"
          f"仅左 {agreement['only_left']}、仅右 {agreement['only_right']}、"
          f"内容不同 {agreement['differing_buckets']}）", flush=True)

    rows = [
        {
            "exp": "e12",
            "engine": "spark",
            "tier": tier,
            "algo": "simhash",
            "input_pairs": prepared["pairs"],
            "input_mb": round(input_mb, 2),
            "parallelism": args.partitions,
            **spark_summary,
            "shuffle_write_bytes": (spark["cost"]["shuffle_write_bytes"] or 0) // args.repeats,
            "shuffle_read_bytes": (spark["cost"]["shuffle_read_bytes"] or 0) // args.repeats,
            "tasks": (spark["cost"]["num_tasks"] or 0) // args.repeats,
            "buckets": agreement["buckets_left"],
            "notes": (f"samples={[round(v, 2) for v in spark['samples']]}; "
                      f"input=local file:// {input_dir}; "
                      f"cost_source={spark['cost']['source']}; "
                      f"buckets_match_mr={agreement['identical']}"),
        },
        {
            "exp": "e12",
            "engine": "mapreduce",
            "tier": tier,
            "algo": "simhash",
            "input_pairs": prepared["pairs"],
            "input_mb": round(input_mb, 2),
            "parallelism": mr.get("map_tasks"),
            "repeats": 1,
            "median_s": round(mr_seconds, 2),
            "min_s": round(mr_seconds, 2),
            "max_s": round(mr_seconds, 2),
            "map_output_bytes": counters.get("MAP_OUTPUT_BYTES"),
            "reduce_shuffle_bytes": counters.get("REDUCE_SHUFFLE_BYTES"),
            "hdfs_read_bytes": counters.get("HDFS_BYTES_READ"),
            "hdfs_write_bytes": counters.get("HDFS_BYTES_WRITTEN"),
            "tasks": (mr.get("map_tasks") or 0) + (mr.get("reduce_tasks") or 0),
            "cpu_ms": counters.get("CPU_MILLISECONDS"),
            "gc_ms": counters.get("GC_TIME_MILLIS"),
            "spilled_records": counters.get("SPILLED_RECORDS"),
            "buckets": agreement["buckets_right"],
            "notes": (f"hadoop={HADOOP_HOME}; jar={MR_JAR.name}; "
                      f"reducers={args.reducers}; map_tasks={mr.get('map_tasks')}; "
                      f"reduce_tasks={mr.get('reduce_tasks')}; "
                      f"wall_s={round(mr['wall_s'], 1)}; "
                      f"input=hdfs {HDFS_INPUT}; "
                      f"map_input_records={counters.get('MAP_INPUT_RECORDS')}; "
                      f"reduce_groups={counters.get('REDUCE_INPUT_GROUPS')}; "
                      f"buckets_written={counters.get('BUCKETS_WRITTEN')}"),
        },
    ]

    csv_path = out / f"e12_mapreduce_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=MERGE_KEY, fieldnames=E12_FIELDS)
    report_path = out / f"e12_mapreduce_{tier.lower()}_report.json"
    report_path.write_text(json.dumps({
        "tier": tier,
        "input": {"pairs": prepared["pairs"], "files": prepared["files"],
                  "bytes": prepared["bytes"], "path": str(input_dir),
                  "hdfs": HDFS_INPUT},
        "spark": {"samples_s": [round(v, 2) for v in spark["samples"]],
                  **spark_summary, "cost": spark["cost"]},
        "mapreduce": {"elapsed_s": round(mr_seconds, 2),
                      "wall_s": round(mr["wall_s"], 2),
                      "map_tasks": mr.get("map_tasks"),
                      "reduce_tasks": mr.get("reduce_tasks"),
                      "reducers": args.reducers,
                      "counters": counters},
        "agreement": agreement,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(scratch, ignore_errors=True)

    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）===")
    print(f"  {'引擎':<12} {'并发':>6} {'中位 s':>9} {'写 MB':>9} {'map 输出 MB':>12} "
          f"{'HDFS 读 MB':>11} {'HDFS 写 MB':>11} {'tasks':>7}")
    for row in rows:
        print(f"  {row['engine']:<12} {row.get('parallelism') or 0:>6} "
              f"{row.get('median_s') or 0:>9.2f} "
              f"{(row.get('shuffle_write_bytes') or 0) / 1e6:>9.1f} "
              f"{(row.get('map_output_bytes') or 0) / 1e6:>12.1f} "
              f"{(row.get('hdfs_read_bytes') or 0) / 1e6:>11.1f} "
              f"{(row.get('hdfs_write_bytes') or 0) / 1e6:>11.1f} "
              f"{row.get('tasks') or 0:>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
