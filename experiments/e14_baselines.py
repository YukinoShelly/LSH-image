"""E14. 补充基线：分布式暴力检索、查询吞吐量与单机/分布式时间对照。

开题申请里承诺过三条基线与一个指标，E1–E13 没有覆盖到：

* 三条基线中的「**分布式暴力搜索**」此前只有单机版本（``eval.brute_force``）；
* 开题列的「**查询吞吐量**」此前只有 E3 的 stage 时间与 ``e03_angular.csv`` 的
  单查询时延，没有「每秒查询数」这个口径；
* 缺一张「同一工作负载、单机 NumPy 与 Spark 并排」的时间对照表。

本脚本在 S 档（500 个查询、32,098 张图）上对三种召回方法各跑单机与 Spark：

=============  ==========================================================
``brute``      全库精确余弦（不用任何 LSH），候选率 100%
``angular``    打包 SimHash 半径扫描：1,280 位签名、汉明半径 576
``band``       分带 SimHash（b=128, r=10）走 B-4 的完整链路（可选探针 m）
=============  ==========================================================

输出 ``results/e14_baselines_<tier>.csv``，每行一个 (方法, 引擎)：

* ``median_s`` / ``qps``：整批查询的中位耗时与吞吐（queries / 秒）；
* ``cand_rate``：平均候选数 / 库大小（``brute`` 恒为 1）；
* ``map_at_100`` 与 ``recall_at_100``：前者按标注正例算 mAP@100，后者是
  与暴力余弦 Top-100 的重合比例（与 E3 同口径）；
* ``shuffle_read_bytes`` / ``shuffle_write_bytes``：最后一次重复由
  :class:`eval.spark_metrics.StageRecorder` 读回的 Shuffle 字节。

口径提醒：Spark 的一行包含「读 Parquet → 分发 → 计算 → 收集」整段，单机
一行是「进程内一次算术」，两者不是同一段工作——所以表里并列的是**同一
召回方法在两个引擎上的整段耗时**，用来看固定开销，不用来宣称加速比。
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np

from common.config import load_config
from eval.metrics import mean_ap
from eval.spark_metrics import StageRecorder
from experiments.retrieval_reference import dataset, write_rows

FIELDS = [
    "exp", "tier", "method", "engine", "queries", "library", "partitions",
    "repeats", "median_s", "min_s", "max_s", "qps", "cand_rate",
    "map_at_100", "recall_at_100", "shuffle_read_bytes", "shuffle_write_bytes",
    "notes",
]

K = 100


# ---------------------------------------------------------------------------
# Shared scoring helpers
# ---------------------------------------------------------------------------


def summarise(samples: list[float], queries: int) -> dict:
    """Median / min / max of the wall-clock samples and the throughput."""
    if not samples:
        raise ValueError("至少需要一次计时")
    median = float(statistics.median(samples))
    return {
        "median_s": round(median, 3),
        "min_s": round(float(min(samples)), 3),
        "max_s": round(float(max(samples)), 3),
        "qps": round(queries / median, 2) if median > 0 else None,
    }


def score_rankings(rankings, labels, oracle) -> dict:
    """mAP@100 on the labelled positives plus the share of the oracle top-100."""
    ap = float(mean_ap(rankings, labels))
    recall = float(np.mean([
        len(set(ranking[:K]) & set(truth)) / float(K)
        for ranking, truth in zip(rankings, oracle)
    ]))
    return {"map_at_100": round(ap, 8), "recall_at_100": round(recall, 8)}


def oracle_rows(x: np.ndarray, q: np.ndarray, ids: np.ndarray) -> list[list[int]]:
    """Brute-force top-100 row indices for every query -- the reference ranking."""
    answer: list[list[int]] = []
    for start in range(0, len(q), 64):
        rows = q[start:start + 64]
        scores = x[rows] @ x.T
        scores[np.arange(len(rows)), rows] = -np.inf
        order = np.argsort(-scores, axis=1)
        answer.extend(order[:, :K].tolist())
    return answer


def positives_rows(pos: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(row) for row in pos]


# ---------------------------------------------------------------------------
# Method 1: brute force (exact cosine over the whole library)
# ---------------------------------------------------------------------------


def brute_single_once(x: np.ndarray, q: np.ndarray) -> list[list[int]]:
    """One in-process pass: chunked `Q @ X.T`, self excluded, top-k per query."""
    rankings: list[list[int]] = []
    for start in range(0, len(q), 64):
        rows = q[start:start + 64]
        scores = x[rows] @ x.T
        scores[np.arange(len(rows)), rows] = -np.inf
        order = np.argsort(-scores, axis=1)
        rankings.extend(order[:, :K].tolist())
    return rankings


def brute_partition(items, qids, qmatrix, k: int = K):
    """One partition of the distributed brute force: rank its slice for every query.

    ``qmatrix`` is a broadcast ``(Q, d)`` float32 block, so every executor holds
    the same queries and only the library slice travels.
    """
    local_ids, local_rows = [], []
    for image_id, vector in items:
        local_ids.append(int(image_id))
        local_rows.append(np.asarray(vector, dtype=np.float32))
    if not local_rows:
        return
    matrix = np.stack(local_rows)
    local_ids = np.asarray(local_ids, dtype=np.int64)
    scores = matrix @ np.asarray(qmatrix, dtype=np.float32).T     # (n_part, Q)
    for column, qid in enumerate(qids):
        column_scores = scores[:, column]
        # 排除查询自身：否则它以余弦 1.0 排第一，把真实命中全挤下一位（AP 直接腰斩）。
        self_row = np.flatnonzero(local_ids == int(qid))
        if self_row.size:
            column_scores = column_scores.copy()
            column_scores[self_row] = -np.inf
        candidates = len(local_ids) - int(self_row.size)
        if len(column_scores) > k:
            take = np.argpartition(-column_scores, k)[:k]
            order = take[np.argsort(-column_scores[take])]
        else:
            order = np.argsort(-column_scores)
        yield int(qid), (candidates,
                         [(int(local_ids[i]), float(column_scores[i])) for i in order
                          if np.isfinite(column_scores[i])])


def brute_spark_once(sc, features_path: Path, partitions: int,
                     queries: list[tuple[int, np.ndarray]]) -> tuple[list[list[int]], list[int]]:
    """Distributed exact cosine: broadcast the queries, each partition ranks its slice."""
    from pipeline.build_index import read_feature_rdd
    from pipeline.query_batch import merge_top

    qids = [int(qid) for qid, _ in queries]
    qmatrix = np.stack([np.asarray(vec, dtype=np.float32) for _, vec in queries])
    broadcast = sc.broadcast(qmatrix)
    library = read_feature_rdd(sc, features_path).repartition(partitions)
    pairs = library.mapPartitions(
        lambda items: brute_partition(items, qids, broadcast.value, K))
    merged = pairs.reduceByKey(lambda left, right: merge_top(left, right, K, False))
    collected = dict(merged.collect())
    rankings, counts = [], []
    for qid, _ in queries:
        count, topk = collected[int(qid)]
        rankings.append([image_id for image_id, _ in topk])
        counts.append(int(count))
    return rankings, counts


# ---------------------------------------------------------------------------
# Method 2: packed SimHash radius scan
# ---------------------------------------------------------------------------


def angular_single_once(x: np.ndarray, ids: np.ndarray, q: np.ndarray,
                        planes: np.ndarray) -> tuple[list[list[int]], list[int]]:
    from lsh.angular import AngularIndex

    index = AngularIndex(x, planes)
    rankings, counts = [], []
    for row in q:
        found = index.positions(x[row])
        found = found[found != row]
        similarity = x[found] @ x[row]
        best = found[np.lexsort((ids[found], -similarity))[:K]]
        rankings.append(best.tolist())
        counts.append(int(len(found)))
    return rankings, counts


def angular_spark_once(sc, features_path: Path, partitions: int,
                       queries: list[tuple[int, np.ndarray]],
                       planes: np.ndarray) -> tuple[list[list[int]], list[int]]:
    from pipeline.angular_batch import angular_batch
    from pipeline.build_index import read_feature_rdd

    gallery = read_feature_rdd(sc, features_path).partitionBy(partitions)
    results = angular_batch(gallery, queries, planes)
    rankings, counts = [], []
    for qid, _ in queries:
        count, hits = results[int(qid)]
        rankings.append([image_id for image_id, _ in hits])
        counts.append(int(count))
    return rankings, counts


# ---------------------------------------------------------------------------
# Method 3: the banded B-4 chain
# ---------------------------------------------------------------------------


def band_spark_once(context, config, tier: str, probes: int, k: int,
                    features_path=None) -> tuple[list[list[int]], dict]:
    from pipeline.build_index import params_from_config
    from pipeline.query_batch import query_batch

    params = params_from_config(config, "simhash")
    started = time.time()
    result = query_batch(
        context, config, "simhash", tier, params=params,
        probe_count=int(probes), topk=k, features_path=features_path,
    )
    elapsed = time.time() - started
    rankings = [list(row["topk_ids"]) for row in result.rows]
    summary = dict(result.summary)
    summary["elapsed_s"] = elapsed
    return rankings, summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def to_row_indices(rankings, ids: np.ndarray) -> list[list[int]]:
    row_of = {int(image_id): row for row, image_id in enumerate(ids)}
    return [[row_of[int(image_id)] for image_id in ranking] for ranking in rankings]


METHOD_ORDER = {"brute": 0, "angular": 1, "band": 2}
ENGINE_ORDER = {"single": 0, "spark": 1}


def merge_rows(path: Path, rows: list[dict]) -> Path:
    """Upsert by ``(method, engine, notes)`` so a partial rerun keeps the other rows."""
    import csv

    existing: dict[tuple[str, str, str], dict] = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                existing[(row["method"], row["engine"], row["notes"])] = row
    for row in rows:
        existing[(row["method"], row["engine"], row["notes"])] = row
    ordered = sorted(
        existing.values(),
        key=lambda row: (METHOD_ORDER.get(row["method"], 9),
                         ENGINE_ORDER.get(row["engine"], 9), row["notes"]),
    )
    write_rows(path, [{key: row.get(key, "") for key in FIELDS} for row in ordered])
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="S")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--band-probes", default="0,1",
                        help="band 方法的探针数列表，m=0 只有原桶")
    parser.add_argument("--methods", default="brute_single,brute_spark,"
                                             "angular_single,angular_spark,band_spark")
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config()
    tier = args.tier.upper()
    out = Path(args.out) if args.out else config.results_root
    features = Path(args.features) if args.features else (
        config.features_dir / f"white_dinov2_{tier.lower()}.parquet"
    )
    if not features.is_file():
        raise SystemExit(f"缺少特征 {features}")
    x, ids, q, pos = dataset(features, config.data_root / "parquet")
    labels = positives_rows(pos)
    oracle = oracle_rows(x, q, ids)
    queries = [(int(ids[row]), x[row]) for row in q]
    methods = [name.strip() for name in args.methods.split(",") if name.strip()]

    rows: list[dict] = []

    def emit(method: str, engine: str, samples, rankings, counts, notes: str,
             shuffle=(None, None)):
        scored = score_rankings(rankings, labels, oracle)
        row = {
            "exp": "e14", "tier": tier, "method": method, "engine": engine,
            "queries": len(q), "library": int(len(ids)),
            "partitions": args.partitions if engine == "spark" else 1,
            "repeats": len(samples),
        }
        row.update(summarise(samples, len(q)))
        row["cand_rate"] = round(float(np.mean(counts)) / float(len(ids)), 6)
        row.update(scored)
        row["shuffle_read_bytes"] = shuffle[0]
        row["shuffle_write_bytes"] = shuffle[1]
        row["notes"] = notes
        rows.append(row)
        print(row, flush=True)

    # ---- single-process brute force --------------------------------------
    if "brute_single" in methods:
        samples, rankings = [], None
        for _ in range(args.repeats):
            started = time.time()
            rankings = brute_single_once(x, q)
            samples.append(time.time() - started)
        emit("brute", "single", samples, rankings, [len(ids) - 1] * len(q),
             "全库精确余弦，不用 LSH；候选率 100%")

    context = None
    if any(name.endswith("_spark") for name in methods):
        from common.spark_session import create_context
        context = create_context(config, local=args.local, master=args.master,
                                 app_name="E14-Baselines")

    try:
        # ---- Spark brute force -------------------------------------------
        if "brute_spark" in methods and context is not None:
            recorder = StageRecorder(context)
            samples, rankings, counts, shuffle = [], None, None, (None, None)
            for repeat in range(args.repeats):
                recorder.start()
                started = time.time()
                rankings, counts = brute_spark_once(context, features, args.partitions, queries)
                samples.append(time.time() - started)
                cost = recorder.finish()
                if repeat == args.repeats - 1:
                    shuffle = (cost.get("shuffle_read_bytes"), cost.get("shuffle_write_bytes"))
            emit("brute", "spark", samples, to_row_indices(rankings, ids), counts,
                 "广播查询矩阵，各分区对自身切片算精确余弦后归并 Top-k", shuffle)

        # ---- single-process signature scan --------------------------------
        if "angular_single" in methods:
            from lsh.simhash import make_hyperplanes
            from pipeline.build_index import params_from_config

            seed = params_from_config(config, "simhash").seed
            planes = make_hyperplanes(x.shape[1], 128, 10, seed)
            samples, rankings, counts = [], None, None
            for _ in range(args.repeats):
                started = time.time()
                rankings, counts = angular_single_once(x, ids, q, planes)
                samples.append(time.time() - started)
            emit("angular", "single", samples, rankings, counts,
                 f"打包 SimHash 扫描，1,280 位、汉明半径 576，种子 {seed}")

        # ---- Spark signature scan ----------------------------------------
        if "angular_spark" in methods and context is not None:
            from lsh.simhash import make_hyperplanes
            from pipeline.build_index import params_from_config

            seed = params_from_config(config, "simhash").seed
            planes = make_hyperplanes(x.shape[1], 128, 10, seed)
            recorder = StageRecorder(context)
            samples, rankings, counts, shuffle = [], None, None, (None, None)
            for repeat in range(args.repeats):
                recorder.start()
                started = time.time()
                rankings, counts = angular_spark_once(
                    context, features, args.partitions, queries, planes)
                samples.append(time.time() - started)
                cost = recorder.finish()
                if repeat == args.repeats - 1:
                    shuffle = (cost.get("shuffle_read_bytes"), cost.get("shuffle_write_bytes"))
            emit("angular", "spark", samples, to_row_indices(rankings, ids), counts,
                 "分区广播签名扫描 + 精确余弦重排", shuffle)

        # ---- banded B-4 chain --------------------------------------------
        if "band_spark" in methods and context is not None:
            for probes in [int(value) for value in args.band_probes.split(",") if value.strip()]:
                recorder = StageRecorder(context)
                recorder.start()
                rankings, summary = band_spark_once(
                    context, config, tier, probes, args.topk, features_path=features)
                cost = recorder.finish()
                counts = None
                rankings = to_row_indices(rankings, ids)
                # band 路径的候选数来自 QueryResult.summary（每查询平均）
                mean_candidates = float(summary.get("mean_candidates", 0.0))
                counts = [mean_candidates] * len(q)
                emit("band", "spark", [float(summary["elapsed_s"])], rankings, counts,
                     f"分带 SimHash（b=128 r=10）m={probes}，完整 B-4 链路",
                     (cost.get("shuffle_read_bytes"), cost.get("shuffle_write_bytes")))

        merge_rows(out / f"e14_baselines_{tier.lower()}.csv", rows)
    finally:
        if context is not None:
            context.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
