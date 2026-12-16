"""E3 end-to-end accuracy: brute-force mAP vs LSH + rerank mAP -- task A-8.

The handbook's acceptance criterion (section 12, member A) is

    mAP loss = brute-force mAP - (LSH + rerank) mAP  <=  0.01

and E3 is the experiment that produces both sides, for the parameter set E2 picked,
on the same features, the same library and the same queries.

Two things decide whether the number means anything:

1. **One AP definition for both sides.** Both use
   :func:`eval.metrics.average_precision` (non-interpolated, query excluded from
   its own positives), because comparing an interpolated AP against a
   non-interpolated one would manufacture or hide a difference of the same size as
   the threshold. The handbook asks for exactly one 口径, noted in the report.
2. **A truncation baseline.** The oracle ranks all 32,098 images while the LSH
   side can only return ``k``. Part of any gap is therefore pure truncation, not a
   loss caused by LSH. :func:`measure_oracle` reports the full-ranking mAP *and*
   the mAP of the oracle truncated to the same ``k``, so the gap decomposes as

       brute_map (full) - lsh_map  =  truncation_loss  +  lsh_loss

   and only ``lsh_loss`` is what the approximation costs.

Recall and candidate rate are not recomputed here: E2 already measured them for
exactly these ``(b, r, m)`` points in ``results/e02_measured_s.csv``, and the
theoretical ``pred_recall`` / ``pred_cand_rate`` come from
``results/params_grid_s.csv``. Joining them keeps one number, one source.

Deliverable: ``results/metrics_e03.csv`` with the unified 16.5 header.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from common.config import load_config
from eval.metrics import average_precision
from eval.spark_metrics import UNIFIED_FIELDS, StageRecorder, collect_stage_metrics
from pipeline.build_index import params_from_config
from pipeline.query_batch import query_batch

__all__ = [
    "E3_FIELDS",
    "parse_grid",
    "measure_oracle",
    "measure_lsh",
    "load_e02_measured",
]

DESCRIPTION = "E3 端到端准确率：暴力 mAP vs LSH+重排 mAP（A-8）"

#: Unified experiment header, contract 16.5. Owned by B-7; imported so the two
#: writers can never drift. Fields that do not apply stay empty.
E3_FIELDS = UNIFIED_FIELDS


def parse_grid(text: str) -> list[tuple[int, int, int]]:
    """``"128:10:0,64:8:2"`` -> ``[(128, 10, 0), (64, 8, 2)]``."""
    points = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            raise SystemExit(f"网格项 {item!r} 应为 b:r:m")
        points.append((int(parts[0]), int(parts[1]), int(parts[2])))
    if not points:
        raise SystemExit("网格为空")
    return points


# ---------------------------------------------------------------------------
# Oracle side -- the brute-force ranking the LSH result is compared against
# ---------------------------------------------------------------------------


def measure_oracle(config, tier: str, features_path=None, topk: int = 100,
                   chunk: int = 64) -> dict:
    """Full-ranking brute-force mAP, plus the same oracle truncated to ``topk``.

    Both the truncated mAP and the per-query rankings are returned so the LSH side
    is scored against exactly the same queries and positives.
    """
    from eval.brute_force import align_ground_truth, evaluate, load_feature_matrix, load_ground_truth

    model = str(config.feature.get("model", "dinov2"))
    path = Path(features_path) if features_path is not None else (
        config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    )
    if not path.is_file():
        raise SystemExit(f"缺少白化特征：{path}（先跑 features.whiten --spark）")

    matrix, ids = load_feature_matrix(path)
    gt_ids, gt_groups, gt_is_query = load_ground_truth(config.data_root / "parquet")
    groups, is_query = align_ground_truth(ids, gt_ids, gt_groups, gt_is_query)

    started = time.time()
    result = evaluate(matrix, ids, groups, is_query, topk=topk, chunk=chunk)
    qids = np.asarray(result["qids"], dtype=np.int64)
    topk_ids = np.asarray(result["topk_ids"], dtype=np.int64)

    positives = _positives_by_qid(result, ids, groups)
    # Truncated mAP: same queries and positives, ranking cut at ``topk``.
    ap_truncated = [
        average_precision(row.tolist(), expected)
        for row, expected in zip(topk_ids, positives)
    ]

    return {
        "mAP": float(result["mAP"]),
        "mAP_at_k": float(np.mean(ap_truncated)),
        "qids": qids,
        "topk_ids": topk_ids,
        "positives": {int(qid): set(int(v) for v in expected)
                      for qid, expected in zip(qids, positives)},
        "library": int(result["library"]),
        "queries": int(result["queries"]),
        "elapsed_s": round(time.time() - started, 1),
    }


def _positives_by_qid(result, ids, groups):
    """Positives per query, from the Parquet ``group`` column (same as ``evaluate``)."""
    from eval.brute_force import positives_for

    lookup = {int(image_id): row for row, image_id in enumerate(ids)}
    positives = []
    for qid in result["qids"]:
        positives.append(positives_for(lookup[int(qid)], groups, ids))
    return positives


# ---------------------------------------------------------------------------
# LSH side
# ---------------------------------------------------------------------------


def measure_lsh(context, config, tier: str, bands: int, rows: int, probes: int,
                positives: dict, k: int, features_path=None, rerank: str = "broadcast",
                chunk: int = 64) -> dict:
    """Run B-4 for one ``(b, r, m)`` and score its rankings with the oracle's AP."""
    params = params_from_config(config, "simhash", bands=int(bands), rows=int(rows))
    started = time.time()
    result = query_batch(
        context, config, "simhash", tier, params=params, probe_count=int(probes),
        topk=k, rerank=rerank, chunk=chunk, features_path=features_path,
    )
    elapsed = round(time.time() - started, 1)

    ap_scores, missing = [], 0
    for row in result.rows:
        qid = int(row["qid"])
        expected = positives.get(qid)
        if not expected:
            missing += 1
            continue
        ap_scores.append(average_precision(row["topk_ids"], expected))

    return {
        "params": params,
        "mAP": float(np.mean(ap_scores)) if ap_scores else 0.0,
        "queries": len(ap_scores),
        "queries_without_positives": missing,
        "cand_rate": float(result.summary.get("cand_rate", 0.0)),
        "mean_candidates": float(result.summary.get("mean_candidates", 0.0)),
        "elapsed_s": elapsed,
        "rows": result.rows,
    }


# ---------------------------------------------------------------------------
# Joins with E2 / A-3 deliverables
# ---------------------------------------------------------------------------


def read_csv_rows(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_e02_measured(results_root: Path, tier: str) -> dict:
    """``(b, r, m) -> {recall, cand_rate}`` from the E2 measured sweep."""
    rows = read_csv_rows(Path(results_root) / f"e02_measured_{tier.lower()}.csv")
    return {
        (int(row["b"]), int(row["r"]), int(row["m"])): {
            "recall": float(row["recall"]),
            "cand_rate": float(row["cand_rate"]),
        }
        for row in rows
    }


def load_params_grid(results_root: Path, tier: str) -> dict:
    """``(b, r) -> {R_hat, C_hat}`` from the A-3 theoretical grid."""
    rows = read_csv_rows(Path(results_root) / f"params_grid_{tier.lower()}.csv")
    return {
        (int(row["b"]), int(row["r"])): {
            "pred_recall": float(row["R_hat"]),
            "pred_cand_rate": float(row["C_hat"]),
        }
        for row in rows
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _fmt(value) -> str:
    return "" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--tier", default="S")
    parser.add_argument("--grid", default="128:10:0,128:10:1,128:10:2,"
                                        "64:8:0,64:8:1,64:8:2,"
                                        "128:8:0,128:8:1,128:8:2",
                        help="b:r:m 列表，默认取 A-3 网格里三组 feasible 配置 × m∈{0,1,2}")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--rerank", default="broadcast", choices=("broadcast", "join"))
    parser.add_argument("--workers", type=int, default=2, help="仅用于 CSV 记录")
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    tier = args.tier.upper()
    grid = parse_grid(args.grid)
    out_root = Path(args.out) if args.out is not None else config.results_root

    print(f"=== E3 端到端准确率：档位 {tier}，k={args.topk} ===")
    print(f"  配置: {grid}")

    oracle = measure_oracle(config, tier, features_path=args.features, topk=args.topk,
                            chunk=args.chunk)
    positives = oracle["positives"]
    oracle_top = {int(qid): set(int(v) for v in row)
                  for qid, row in zip(oracle["qids"], oracle["topk_ids"])}
    truncation_loss = oracle["mAP"] - oracle["mAP_at_k"]

    print()
    print(f"=== 暴力真值（A-6） ===")
    print(f"  全排序 mAP        : {oracle['mAP']:.4f}")
    print(f"  截断到 top-{args.topk} mAP : {oracle['mAP_at_k']:.4f}")
    print(f"  纯截断损失        : {truncation_loss:.4f}（与 LSH 无关的下界）")
    print(f"  查询 / 库         : {oracle['queries']} / {oracle['library']}")

    measured = load_e02_measured(out_root, tier)
    theory = load_params_grid(out_root, tier)

    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e03-end-to-end-{tier}")
    recorder = StageRecorder(context)
    if not recorder.available():
        print("  Spark 计量不可用，shuffle 列将留空（契约 16.5：不适用的字段留空）")
    rows: list[dict] = []
    try:
        print()
        print(f"=== LSH + 重排 ===")
        print(f"  {'b':>4} {'r':>3} {'m':>3} {'lsh mAP':>8} {'损失':>8} {'LSH 损失':>9} "
              f"{'候选率':>8} {'写 MB':>7} {'读 MB':>7}")
        for bands, rows_count, probes in grid:
            # B-7: Spark's counters are cumulative per application, so each
            # configuration is costed by snapshotting around it.
            recorder.start()
            result = measure_lsh(
                context, config, tier, bands, rows_count, probes, positives, args.topk,
                features_path=args.features, rerank=args.rerank, chunk=args.chunk,
            )
            cost = recorder.finish()
            # Ranking overlap against the oracle top-k, recomputed with the real sets.
            overlaps = [
                len(set(row["topk_ids"]) & oracle_top[int(row["qid"])]) / float(args.topk)
                for row in result["rows"] if int(row["qid"]) in oracle_top
            ]
            overlap = float(np.mean(overlaps)) if overlaps else 0.0

            loss = oracle["mAP"] - result["mAP"]
            lsh_only = loss - truncation_loss
            measured_row = measured.get((bands, rows_count, probes), {})
            theory_row = theory.get((bands, rows_count), {}) if probes == 0 else {}
            params = result["params"]

            # Contract 16.5: a field that could not be measured stays blank, so it
            # must not print as "0.0" -- zero shuffle is a real (and different)
            # measurement from "the collector could not reach Spark".
            write_txt = ("-" if cost["shuffle_write_bytes"] is None
                         else f"{cost['shuffle_write_bytes'] / 1048576:.1f}")
            read_txt = ("-" if cost["shuffle_read_bytes"] is None
                        else f"{cost['shuffle_read_bytes'] / 1048576:.1f}")
            print(f"  {bands:>4} {rows_count:>3} {probes:>3} {result['mAP']:>8.4f} "
                  f"{loss:>8.4f} {lsh_only:>9.4f} {result['cand_rate']:>8.4f} "
                  f"{write_txt:>7} {read_txt:>7}")

            rows.append({
                "exp": "e03",
                "tier": tier,
                "algo": "simhash",
                "feature": str(config.feature.get("model", "dinov2")),
                "b": bands,
                "r": rows_count,
                "m": probes,
                "k_sig": bands * rows_count,
                "seed": params.seed,
                "n_parts": int(config.index.get("partitions", 8)),
                "workers": args.workers,
                "brute_map": _fmt(oracle["mAP"]),
                "lsh_map": _fmt(result["mAP"]),
                "map_loss": _fmt(loss),
                "recall_at_100": _fmt(overlap),
                "cand_rate": _fmt(result["cand_rate"]),
                "pred_recall": _fmt(theory_row.get("pred_recall")),
                "pred_cand_rate": _fmt(theory_row.get("pred_cand_rate")),
                "stage_time_s": f"{result['elapsed_s']:.1f}",
                "shuffle_read_bytes": cost["shuffle_read_bytes"],
                "shuffle_write_bytes": cost["shuffle_write_bytes"],
                "notes": (f"oracle_at_k={oracle['mAP_at_k']:.4f}; "
                          f"truncation_loss={truncation_loss:.4f}; "
                          f"lsh_attributable_loss={lsh_only:.4f}; "
                          f"recall_at_100=与暴力 top{args.topk} 的排序重合比例; "
                          f"e2_cand_recall={measured_row.get('recall', '')}; "
                          f"cost_source={cost['source']}"),
            })
            # Write through B-7 so every experiment lands in the same CSV with
            # the same merge key; the numbers that do not fit 16.5 (numTasks,
            # executorRunTime) go to results/spark_metrics_e03.json.
            collect_stage_metrics("e03", rows[-1], cost=cost, results_dir=out_root)
    finally:
        context.stop()

    path = out_root / "metrics_e03.csv"
    print()
    print(f"=== 已写入 {path}（契约 16.5 表头，{len(rows)} 行）===")
    best = max(rows, key=lambda row: float(row["lsh_map"])) if rows else None
    if best:
        print(f"  最高 LSH mAP: b={best['b']} r={best['r']} m={best['m']} "
              f"-> {best['lsh_map']}（损失 {best['map_loss']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
