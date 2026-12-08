"""Brute-force cosine retrieval: the ground-truth baseline of handbook 8.3.

Given the L2-normalized feature matrix, every query is scored against the whole
library with one matrix multiply -- no approximation, so the ranking *is* the
ground truth the LSH results will be measured against.

Outputs (handbook 8.3 asks for a cached ``gt_topk`` that all experiments share):

* ``<out>/gt_topk_s_<model>.npz`` - query ids, the top-k neighbour ids and their
  cosine scores
* ``<out>/e01_feature_selection.csv`` - one row per model, upserted, which is
  the E1 feature-selection table

Reported numbers:

* **mAP** - mean of :func:`eval.metrics.average_precision` over the 500 Holidays
  queries, using the full ranking and counting missing positives as zero;
* **PosRecall@k** - mean fraction of a query's positives that land in the top k.
  (Handbook 8.2's ``Recall@k`` with denominator k belongs to the *LSH layer*,
  where candidates are compared against this brute-force list; this column is
  the retrieval-level number for the feature table.)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from eval.metrics import average_precision


def load_features(features_dir: Path, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.load(features_dir / f"features_{model}.npy")
    ids = np.load(features_dir / "ids.npy")
    groups = np.load(features_dir / "groups.npy")
    is_query = np.load(features_dir / "is_query.npy")
    if matrix.shape[0] != ids.shape[0] != groups.shape[0] != is_query.shape[0]:
        raise SystemExit("feature matrix and key arrays disagree on row count")
    if not np.all(np.isfinite(matrix)):
        raise SystemExit("feature matrix contains non-finite values")
    return matrix, ids, groups, is_query


def positives_for(row: int, groups: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Every image in the same ground-truth group, excluding the query itself."""
    group = groups[row]
    if group == -1:
        raise SystemExit(f"row {row} is interference (group=-1) and cannot be a query")
    members = np.flatnonzero(groups == group)
    return ids[members[members != row]]


def evaluate(
    matrix: np.ndarray,
    ids: np.ndarray,
    groups: np.ndarray,
    is_query: np.ndarray,
    topk: int = 100,
    chunk: int = 64,
) -> dict:
    query_rows = np.flatnonzero(is_query)
    if query_rows.size == 0:
        raise SystemExit("no query rows found (is_query is all false)")
    library = matrix.shape[0]

    average_precisions: list[float] = []
    first_hits: list[int] = []
    recall_at: dict[int, list[float]] = {10: [], 100: []}
    topk_ids = np.empty((query_rows.size, topk), dtype=np.int64)
    topk_scores = np.empty((query_rows.size, topk), dtype=np.float32)
    started = time.time()

    for start in range(0, query_rows.size, chunk):
        rows = query_rows[start:start + chunk]
        scores = (matrix[rows] @ matrix.T).astype(np.float32, copy=False)
        for offset, row in enumerate(rows):
            scores[offset, row] = -np.inf                      # never return the query
        order = np.argsort(-scores, axis=1)
        positions = start + np.arange(len(rows))
        topk_ids[positions] = ids[order[:, :topk]]
        topk_scores[positions] = np.take_along_axis(scores, order[:, :topk], axis=1)

        for offset, row in enumerate(rows):
            ranked = ids[order[offset]]
            positives = positives_for(row, groups, ids)
            average_precisions.append(average_precision(ranked, positives))
            hits = np.flatnonzero(np.isin(ranked, positives))
            first_hits.append(int(hits[0]) + 1 if hits.size else library)
            for k in recall_at:
                recall_at[k].append(float(np.count_nonzero(hits < k)) / len(positives))

    return {
        "model_rows": int(query_rows.size),
        "library": int(library),
        "positives": int(sum(len(positives_for(row, groups, ids)) for row in query_rows)),
        "mAP": float(np.mean(average_precisions)),
        "median_first_hit": int(np.median(first_hits)),
        "pos_recall@10": float(np.mean(recall_at[10])),
        "pos_recall@100": float(np.mean(recall_at[100])),
        "elapsed_seconds": round(time.time() - started, 1),
        "_ap": average_precisions,
        "topk_ids": topk_ids,
        "topk_scores": topk_scores,
        "query_ids": ids[query_rows],
    }


CSV_FIELDS = [
    "model", "dim", "library", "queries", "positives",
    "mAP", "pos_recall@10", "pos_recall@100", "median_first_hit",
    "elapsed_s", "finished_at",
]


def upsert_csv(path: Path, row: dict) -> None:
    rows: list[dict] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [existing for existing in csv.DictReader(handle) if existing["model"] != row["model"]]
    rows.append(row)
    rows.sort(key=lambda item: -float(item["mAP"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="暴力余弦检索，生成 ground truth 与 E1 特征表")
    parser.add_argument("--features", type=Path, required=True, help="特征目录")
    parser.add_argument("--model", required=True, help="模型名（resnet50 / dinov2 / clip）")
    parser.add_argument("--out", type=Path, required=True, help="结果目录")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=64, help="每批查询数（控制内存）")
    args = parser.parse_args(argv)

    matrix, ids, groups, is_query = load_features(args.features, args.model)
    print(f"=== {args.model}: {matrix.shape[0]} 张 × {matrix.shape[1]} 维，"
          f"{int(is_query.sum())} 个查询 ===")
    result = evaluate(matrix, ids, groups, is_query, topk=args.topk, chunk=args.chunk)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / f"gt_topk_s_{args.model}.npz",
        query_ids=result["query_ids"],
        neighbour_ids=result["topk_ids"],
        scores=result["topk_scores"],
        average_precisions=np.array(result["_ap"]),
    )

    meta_path = args.features / f"meta_{args.model}.json"
    dim = int(json.loads(meta_path.read_text())["dim"]) if meta_path.is_file() else matrix.shape[1]
    row = {
        "model": args.model,
        "dim": dim,
        "library": result["library"],
        "queries": result["model_rows"],
        "positives": result["positives"],
        "mAP": f"{result['mAP']:.4f}",
        "pos_recall@10": f"{result['pos_recall@10']:.4f}",
        "pos_recall@100": f"{result['pos_recall@100']:.4f}",
        "median_first_hit": result["median_first_hit"],
        "elapsed_s": result["elapsed_seconds"],
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    upsert_csv(args.out / "e01_feature_selection.csv", row)

    print(f"  mAP              : {result['mAP']:.4f}")
    print(f"  PosRecall@10     : {result['pos_recall@10']:.4f}")
    print(f"  PosRecall@100    : {result['pos_recall@100']:.4f}")
    print(f"  首个正例的中位名次: {result['median_first_hit']}")
    print(f"  耗时             : {result['elapsed_seconds']}s")
    print(f"  已写入 {args.out / 'e01_feature_selection.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
