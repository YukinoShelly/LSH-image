"""E2 (part 2): measured candidate recall and candidate rate -- task A-8.

Part 1 (``experiments/e02_simhash_params.py``) predicts, for every ``(b, r)``:

    R_hat(b, r) = E_{s ~ F_pos}[1 - (1 - p(s)^r)^b]        # 正例被找到的概率
    C_hat(b, r) = E_{s ~ F_all}[1 - (1 - p(s)^r)^b]        # 候选率

This script produces the measured counterpart by pushing the same configuration
through the real B-3 index and the real B-4 query chain, so E2 can report the
relative error against the handbook's 10% budget.

What is measured, and why it is *not* Recall@100:

``R_hat`` is the probability that a **true positive** ends up in the candidate
set, so the measured side has to be "fraction of a query's positives that the
index actually returns as candidates". Recall@100 is a different quantity (it
compares against the brute-force top-100, which contains neighbours far below the
banding threshold) and would look much lower for a correct implementation. Both
are reported by B-4's own run; only the positives-based recall is comparable to
``R_hat``.

Candidate computation reuses ``pipeline.build_index`` and ``pipeline.query_batch``
rather than re-deriving anything here: if B's index or probe keys were wrong, this
number would be wrong, which is exactly the cross-check E2 wants.

Deliverable: ``results/e02_measured_<tier>.csv`` with columns
``b, r, m, k_sig, queries, positives, mean_candidates, cand_rate, recall``.
Feed it to part 1 with ``--measured``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from common.config import load_config
from eval.spark_metrics import StageRecorder
from pipeline.build_index import IndexParams, build_index, params_from_config
from pipeline.query_batch import build_query_rdd, candidate_pairs, load_query_ids, query_key_rdd

__all__ = ["MODE_NAMES", "MEASURED_FIELDS", "load_positives", "measure_config", "run_sweep"]

MEASURED_FIELDS = [
    "b", "r", "m", "k_sig", "queries", "positives", "mean_candidates", "cand_rate", "recall",
]

#: B-7 cost columns. Kept beside the measurement rather than inside contract 16.5:
#: ``recall`` here is the candidate-layer positive recall, which is *not* the
#: ``recall_at_100`` column of 16.5, so writing this sweep into
#: ``metrics_e02.csv`` would misreport a different quantity under a contract name.
COST_FIELDS = ("shuffle_read_bytes", "shuffle_write_bytes", "cost_source")

MODE_NAMES = "E2 第二部分：SimHash 参数实测（A-8）"


def load_positives(path) -> dict[int, set[int]]:
    """``gt_holidays.json`` -> ``query id -> {positive ids}`` (contract C-2)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not raw:
        raise SystemExit(f"{path} 是空的")
    return {int(query): {int(value) for value in positives} for query, positives in raw.items()}


def _collect_candidates(candidates):
    """``RDD[(qid, id)]`` -> ``{qid: [ids]}`` with every partition merged in.

    ``distinct`` partitions by the hash of the whole ``(qid, id)`` tuple, so one
    query's candidates are spread over all partitions -- collecting them needs a
    ``reduceByKey``, not a plain ``collect`` into a dict, which would silently keep
    only the last partition's share.
    """
    merged = candidates.map(
        lambda pair: (int(pair[0]), [int(pair[1])])
    ).reduceByKey(lambda left, right: left + right)
    return dict(merged.collect())


def measure_config(context, config, tier, params: IndexParams, probes: int,
                   positives, query_ids, n_db: int) -> dict:
    """Build the index, run the probes, and score the candidate sets."""
    started = time.time()
    index_result = build_index(
        context, config, params.algo, tier, params=params, with_stats=False
    )
    index = index_result.index
    queries = build_query_rdd(context, config, tier, query_ids, algo=params.algo).cache()
    try:
        keys = query_key_rdd(queries, params, probes)
        candidates = candidate_pairs(index, keys, index.getNumPartitions()).cache()
        collected = _collect_candidates(candidates)
        candidates.unpersist()
    finally:
        queries.unpersist()
        index.unpersist()

    recalls, rates, counts = [], [], []
    for qid in query_ids:
        found = set(collected.get(int(qid), ()))
        expected = positives.get(int(qid), set())
        counts.append(len(found))
        # ``expected`` is empty for a query that belongs to another dataset; those
        # queries still count towards the candidate rate but not towards recall.
        if expected:
            recalls.append(len(found & expected) / len(expected))
        rates.append(len(found) / float(n_db))

    return {
        "b": int(params.bands),
        "r": int(params.rows),
        "m": int(probes),
        "k_sig": int(params.bands) * int(params.rows),
        "queries": len(counts),
        "positives": int(sum(len(positives.get(int(qid), ())) for qid in query_ids)),
        "mean_candidates": round(float(np.mean(counts)), 2) if counts else 0.0,
        "cand_rate": round(float(np.mean(rates)), 6) if rates else 0.0,
        "recall": round(float(np.mean(recalls)), 6) if recalls else 0.0,
        "elapsed_s": round(time.time() - started, 1),
    }


def write_measured_csv(path, rows) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = MEASURED_FIELDS + ["elapsed_s"] + list(COST_FIELDS)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return path


def parse_config(text: str) -> tuple[int, int]:
    bands, rows = text.split(":")
    return int(bands), int(rows)


def run_sweep(context, config, tier, positives, query_ids, n_db,
              bands_grid, rows_grid, base_probes, extra_probes, extra_configs,
              recorder=None):
    """Measure the whole grid at ``base_probes``, then the extra probes on a subset.

    ``recorder`` is a B-7 :class:`~eval.spark_metrics.StageRecorder`.  Spark's
    counters are cumulative per application, so it is snapshotted around each
    configuration to attribute the build-and-query cost of that configuration.
    """
    def measure(params, probes):
        if recorder is None:
            return measure_config(context, config, tier, params, probes,
                                  positives, query_ids, n_db)
        recorder.start()
        row = measure_config(context, config, tier, params, probes,
                             positives, query_ids, n_db)
        cost = recorder.finish()
        row["shuffle_read_bytes"] = cost["shuffle_read_bytes"]
        row["shuffle_write_bytes"] = cost["shuffle_write_bytes"]
        row["cost_source"] = cost["source"]
        return row

    rows: list[dict] = []
    total = len(bands_grid) * len(rows_grid)
    done = 0
    for bands in bands_grid:
        for rows_count in rows_grid:
            params = params_from_config(config, "simhash", bands=int(bands), rows=int(rows_count))
            done += 1
            print(f"[{done}/{total}] b={bands} r={rows_count} m={base_probes} ...", flush=True)
            row = measure(params, base_probes)
            rows.append(row)
            print(f"      R={row['recall']:.4f}  C={row['cand_rate']:.4f}  "
                  f"cand={row['mean_candidates']:.0f}  ({row['elapsed_s']}s)  "
                  f"shuffle 写={row.get('shuffle_write_bytes')} 读={row.get('shuffle_read_bytes')}",
                  flush=True)

    for bands, rows_count in extra_configs:
        for probes in extra_probes:
            params = params_from_config(config, "simhash", bands=int(bands), rows=int(rows_count))
            print(f"[extra] b={bands} r={rows_count} m={probes} ...", flush=True)
            row = measure(params, probes)
            rows.append(row)
            print(f"      R={row['recall']:.4f}  C={row['cand_rate']:.4f}  "
                  f"cand={row['mean_candidates']:.0f}  ({row['elapsed_s']}s)  "
                  f"shuffle 写={row.get('shuffle_write_bytes')} 读={row.get('shuffle_read_bytes')}",
                  flush=True)
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=MODE_NAMES)
    parser.add_argument("--tier", default="S")
    parser.add_argument("--bands", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--rows", type=int, nargs="+", default=[8, 10, 12, 14])
    parser.add_argument("--probes", type=int, default=0,
                        help="全网格使用的多探针数（理论对照必须用 0）")
    parser.add_argument("--extra-probes", type=int, nargs="+", default=[1, 2],
                        help="在 --extra-configs 上额外扫的多探针数")
    parser.add_argument("--extra-configs", default="128:10,64:8,128:8",
                        help="形如 b:r,b:r；默认取理论网格里 feasible 的三组")
    parser.add_argument("--positives", type=Path, default=None,
                        help="gt_holidays.json，默认取 config.results_root")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    tier = args.tier.upper()
    positives_path = args.positives or (config.results_root / "gt_holidays.json")
    positives = load_positives(positives_path)
    query_ids = load_query_ids(config, tier)
    n_db = len(np.loadtxt(config.tier_id_file(tier), dtype=np.int64).ravel())

    extra_configs = [parse_config(item) for item in args.extra_configs.split(",") if item]

    print(f"=== E2 实测：档位 {tier}，{len(query_ids)} 个查询，库 {n_db} 张 ===")
    print(f"  正例来源 : {positives_path}")
    print(f"  网格     : b {args.bands} × r {args.rows} @ m={args.probes}，"
          f"再加 {extra_configs} × m{args.extra_probes}")

    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e02-measured-{tier}")
    recorder = StageRecorder(context)
    if not recorder.available():
        print("  Spark 计量不可用，shuffle 列将留空")
    try:
        rows = run_sweep(context, config, tier, positives, query_ids, n_db,
                         args.bands, args.rows, args.probes,
                         args.extra_probes, extra_configs, recorder=recorder)
    finally:
        context.stop()

    out = args.out or config.results_root
    path = write_measured_csv(out / f"e02_measured_{tier.lower()}.csv", rows)
    print()
    print(f"=== 实测完成，{len(rows)} 组写入 {path} ===")
    print(f"  {'b':>4} {'r':>3} {'m':>3} {'R_meas':>8} {'C_meas':>8} {'cand':>8}")
    for row in sorted(rows, key=lambda item: (item["b"], item["r"], item["m"])):
        print(f"  {row['b']:>4} {row['r']:>3} {row['m']:>3} {row['recall']:>8.4f} "
              f"{row['cand_rate']:>8.4f} {row['mean_candidates']:>8.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
