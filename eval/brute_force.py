"""Brute-force cosine retrieval -> the shared ground truth (task A-6, contract 16.4).

This is the *only* source of truth the LSH pipeline is measured against, so the
output must match contract 16.4 exactly:

    results/gt_topk_<tier>.npz
        qids             int64[Q]         query image ids
        topk_ids         int64[Q, K]      neighbour ids, best first, query excluded
        topk_scores      float32[Q, K]    cosine scores of those neighbours
        pos_cos          float32[...]     cosine of each query to each of its positives
        all_cos_sample   float32[...]     sampled query-vs-random-library cosines

``pos_cos`` and ``all_cos_sample`` are the two distributions that task A-3 needs:
``F_pos`` and ``F_all`` are what turn ``1 - (1 - p**r)**b`` into a *prediction*
of recall and candidate rate. Without them E2 can only plot the theoretical
curve, not compare it with reality.

Feature input follows contract 16.2 (``features/white_<model>_<tier>.parquet``
with ``id`` and ``vec``); the ``.npy`` layout used before the contract existed is
still accepted so the same script can reproduce the earlier E1 numbers.

Two cross-checks the handbook asks for are built in:

* ``--faiss`` compares the top-k ids against ``faiss.IndexFlatIP`` (8.3);
* ``--jaccard`` additionally produces the generalized-Jaccard brute-force top-k
  that E6 needs to separate "MinHash is worse" from "Jaccard is a different task".
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from eval.metrics import average_precision

DEFAULT_TOPK = 100
DEFAULT_CHUNK = 64
ALL_COS_PER_QUERY = 200


# ---------------------------------------------------------------------------
# Loading (contract 16.2 in, 16.4 out)
# ---------------------------------------------------------------------------


def load_feature_matrix(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(matrix, ids)`` from a contract Parquet or from the legacy ``.npy``."""
    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.glob("*.parquet")) or sorted(path.glob("features_*.npy"))
        if not candidates:
            raise SystemExit(f"no feature file found under {path}")
        path = candidates[0]

    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["id", "vec"])
        ids = np.asarray(table.column("id").to_pylist(), dtype=np.int64)
        matrix = np.asarray(table.column("vec").to_pylist(), dtype=np.float32)
    elif path.suffix == ".npy":
        matrix = np.load(path)
        sidecar = path.parent / "ids.npy"
        if not sidecar.is_file():
            raise SystemExit(f"missing {sidecar} next to {path.name}")
        ids = np.load(sidecar)
    else:
        raise SystemExit(f"unsupported feature file: {path}")

    if matrix.ndim != 2 or matrix.shape[0] != ids.shape[0]:
        raise SystemExit(f"feature matrix {matrix.shape} disagrees with ids {ids.shape}")
    if not np.all(np.isfinite(matrix)):
        raise SystemExit("feature matrix contains non-finite values")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.all(norms > 0):
        raise SystemExit("a feature vector has zero norm")
    if not np.allclose(norms, 1.0, atol=1e-3):
        print(f"  ! 特征未归一化（范数 {norms.min():.4f}..{norms.max():.4f}），按余弦处理")
        matrix = matrix / norms[:, None]
    return matrix.astype(np.float32, copy=False), ids.astype(np.int64)


def load_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load ``(ids, groups, is_query)`` from an images Parquet or the legacy ``.npy``s."""
    path = Path(path)
    if path.is_dir() and (path / "groups.npy").is_file():
        ids = np.load(path / "ids.npy")
        groups = np.load(path / "groups.npy")
        is_query = np.load(path / "is_query.npy")
        return ids.astype(np.int64), groups.astype(np.int32), is_query.astype(bool)

    # ``rglob`` so that ``--ground-truth ~/data/parquet`` works with the v3.0
    # per-dataset layout (``parquet/<dataset>/part-*.parquet``) as well as with a
    # flat directory of shards.
    shards = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not shards:
        raise SystemExit(f"no ground-truth parquet under {path}")
    import pyarrow.parquet as pq

    ids, groups, is_query = [], [], []
    for shard in shards:
        table = pq.read_table(shard, columns=["id", "group", "is_query"])
        ids.append(np.asarray(table.column("id").to_pylist(), dtype=np.int64))
        groups.append(np.asarray(table.column("group").to_pylist(), dtype=np.int32))
        is_query.append(np.asarray(table.column("is_query").to_pylist(), dtype=bool))
    return np.concatenate(ids), np.concatenate(groups), np.concatenate(is_query)


def align_ground_truth(
    feature_ids: np.ndarray, gt_ids: np.ndarray, gt_groups: np.ndarray, gt_is_query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reorder ``(groups, is_query)`` to the feature matrix's row order."""
    lookup = {int(image_id): index for index, image_id in enumerate(gt_ids)}
    missing = [int(image_id) for image_id in feature_ids if int(image_id) not in lookup]
    if missing:
        raise SystemExit(f"{len(missing)} feature ids have no ground truth, e.g. {missing[:3]}")
    order = np.array([lookup[int(image_id)] for image_id in feature_ids], dtype=np.int64)
    return gt_groups[order], gt_is_query[order]


# ---------------------------------------------------------------------------
# Brute force
# ---------------------------------------------------------------------------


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
    topk: int = DEFAULT_TOPK,
    chunk: int = DEFAULT_CHUNK,
    all_cos_per_query: int = ALL_COS_PER_QUERY,
    seed: int = 0,
) -> dict:
    """Score every query against the whole library and collect the 16.4 payload."""
    query_rows = np.flatnonzero(is_query)
    if query_rows.size == 0:
        raise SystemExit("no query rows found (is_query is all false)")
    library = matrix.shape[0]
    if topk > library - 1:
        raise SystemExit(f"topk={topk} exceeds the library size {library}")

    rng = np.random.default_rng(seed)
    average_precisions: list[float] = []
    first_hits: list[int] = []
    recall_at: dict[int, list[float]] = {10: [], 100: []}
    topk_ids = np.empty((query_rows.size, topk), dtype=np.int64)
    topk_scores = np.empty((query_rows.size, topk), dtype=np.float32)
    pos_cos: list[np.ndarray] = []
    all_cos: list[np.ndarray] = []
    started = time.time()

    for start in range(0, query_rows.size, chunk):
        rows = query_rows[start:start + chunk]
        scores = (matrix[rows] @ matrix.T).astype(np.float32, copy=False)
        for offset, row in enumerate(rows):
            scores[offset, row] = -np.inf                      # never return the query
        order = np.argsort(-scores, axis=1)
        positions = slice(start, start + len(rows))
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

            # F_pos: cosine of this query to each of its positives
            pos_index = np.flatnonzero(np.isin(ids, positives))
            pos_cos.append(scores[offset, pos_index].astype(np.float32))
            # F_all: sample of the query against random library entries
            sampled = rng.integers(0, library, size=min(all_cos_per_query, library))
            sampled = sampled[sampled != row]
            all_cos.append(scores[offset, sampled].astype(np.float32))

    return {
        "queries": int(query_rows.size),
        "library": int(library),
        "positives": int(sum(len(positives_for(row, groups, ids)) for row in query_rows)),
        "mAP": float(np.mean(average_precisions)),
        "median_first_hit": int(np.median(first_hits)),
        "pos_recall@10": float(np.mean(recall_at[10])),
        "pos_recall@100": float(np.mean(recall_at[100])),
        "elapsed_seconds": round(time.time() - started, 1),
        "qids": ids[query_rows],
        "topk_ids": topk_ids,
        "topk_scores": topk_scores,
        "pos_cos": np.concatenate(pos_cos).astype(np.float32),
        "all_cos_sample": np.concatenate(all_cos).astype(np.float32),
        "average_precisions": np.asarray(average_precisions, dtype=np.float32),
    }


def save_ground_truth(path: Path, result: dict) -> Path:
    """Write the 16.4 payload; every experiment reads this file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        qids=result["qids"],
        topk_ids=result["topk_ids"],
        topk_scores=result["topk_scores"],
        pos_cos=result["pos_cos"],
        all_cos_sample=result["all_cos_sample"],
    )
    return path


# ---------------------------------------------------------------------------
# Cross-checks the handbook asks for
# ---------------------------------------------------------------------------


def faiss_topk(vectors: np.ndarray, query_rows: np.ndarray, topk: int) -> np.ndarray | None:
    """``faiss.IndexFlatIP`` top-k for the same queries; ``None`` if faiss is absent."""
    try:
        import faiss
    except ImportError:
        return None
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    _, indices = index.search(np.ascontiguousarray(vectors[query_rows]), topk + 1)
    return indices


def compare_with_faiss(
    matrix: np.ndarray,
    ids: np.ndarray,
    query_rows: np.ndarray,
    topk_ids: np.ndarray,
    topk: int,
) -> dict:
    """Return the id-set agreement between our top-k and faiss's top-k (8.3).

    faiss returns *row positions*, so they are mapped through ``ids`` before the
    comparison -- comparing positions with image ids would always report zero.
    """
    reference = faiss_topk(matrix, query_rows, topk)
    if reference is None:
        return {"available": False}
    our_sets = [set(np.asarray(row, dtype=np.int64).tolist()) for row in topk_ids]
    overlaps = []
    for row_positions, row_index, ours in zip(reference, query_rows, our_sets):
        neighbours = [int(position) for position in row_positions if int(position) != row_index]
        reference_set = {int(ids[position]) for position in neighbours[:topk]}
        overlaps.append(len(ours & reference_set) / topk)
    return {"available": True, "mean_overlap": float(np.mean(overlaps)),
            "min_overlap": float(np.min(overlaps))}


def jaccard_topk(
    matrix: np.ndarray, query_rows: np.ndarray, topk: int = DEFAULT_TOPK, quant: int = 1000
) -> np.ndarray:
    """Generalized-Jaccard brute-force top-k, the reference for E6's MinHash side."""
    from lsh.minhash import to_multiset_counts

    counts = np.vstack([to_multiset_counts(vector, quant=quant) for vector in matrix])
    result = np.empty((query_rows.size, topk), dtype=np.int64)
    for position, row in enumerate(query_rows):
        numerator = np.minimum(counts[row][None, :], counts).sum(axis=1).astype(np.float64)
        denominator = np.maximum(counts[row][None, :], counts).sum(axis=1).astype(np.float64)
        similarity = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        similarity[row] = -1.0
        result[position] = np.argsort(-similarity)[:topk]
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

E1_CSV_FIELDS = [
    "model", "dim", "library", "queries", "positives",
    "mAP", "pos_recall@10", "pos_recall@100", "median_first_hit",
    "elapsed_s", "finished_at",
]


def upsert_e1_csv(path: Path, row: dict) -> None:
    rows: list[dict] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [existing for existing in csv.DictReader(handle) if existing["model"] != row["model"]]
    rows.append(row)
    rows.sort(key=lambda item: -float(item["mAP"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=E1_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="暴力余弦检索：生成契约 16.4 的 gt_topk")
    parser.add_argument("--features", type=Path, required=True, help="white_*.parquet 或 .npy")
    parser.add_argument("--ground-truth", type=Path, required=True,
                        help="图像 Parquet 目录或含 ids/groups/is_query.npy 的目录")
    parser.add_argument("--out", type=Path, required=True, help="结果目录（写 gt_topk_<tier>.npz）")
    parser.add_argument("--tier", default="S", help="数据档位 S/M/L")
    parser.add_argument("--model", default=None, help="模型名，仅用于 E1 表")
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--seed", type=int, default=0, help="采样 all_cos_sample 的种子")
    parser.add_argument("--faiss", dest="faiss", action="store_true", help="与 faiss 交叉验证")
    parser.add_argument("--no-faiss", dest="faiss", action="store_false")
    parser.add_argument("--jaccard", action="store_true", help="额外输出广义 Jaccard 暴力 top-k（E6 用）")
    parser.add_argument("--e1-csv", type=Path, default=None, help="可选：更新 E1 特征表 CSV")
    parser.set_defaults(faiss=True)
    args = parser.parse_args(argv)

    matrix, ids = load_feature_matrix(args.features)
    gt_ids, gt_groups, gt_is_query = load_ground_truth(args.ground_truth)
    groups, is_query = align_ground_truth(ids, gt_ids, gt_groups, gt_is_query)
    query_rows = np.flatnonzero(is_query)
    print(f"=== {matrix.shape[0]} 张 × {matrix.shape[1]} 维，{query_rows.size} 个查询，"
          f"档位 {args.tier} ===")

    result = evaluate(
        matrix, ids, groups, is_query,
        topk=args.topk, chunk=args.chunk, seed=args.seed,
    )
    print(f"  mAP              : {result['mAP']:.4f}")
    print(f"  PosRecall@10     : {result['pos_recall@10']:.4f}")
    print(f"  PosRecall@100    : {result['pos_recall@100']:.4f}")
    print(f"  首个正例中位名次 : {result['median_first_hit']}")
    print(f"  F_pos 样本       : {result['pos_cos'].size} 个余弦 "
          f"(均值 {result['pos_cos'].mean():.4f})")
    print(f"  F_all 样本       : {result['all_cos_sample'].size} 个余弦 "
          f"(均值 {result['all_cos_sample'].mean():+.4f})")

    tier = args.tier.lower()
    target = save_ground_truth(args.out / f"gt_topk_{tier}.npz", result)
    print(f"  已写入 {target}（契约 16.4 五个字段）")

    if args.faiss:
        check = compare_with_faiss(matrix, ids, query_rows, result["topk_ids"], args.topk)
        if check["available"]:
            print(f"  faiss 交叉验证   : 平均重合 {check['mean_overlap']:.4f}，"
                  f"最差 {check['min_overlap']:.4f}")
            if check["min_overlap"] < 0.99:
                print("  ! 与 faiss 的 top-k 结果不一致，需要排查数值或排序问题")
        else:
            print("  faiss 交叉验证   : 未安装 faiss-cpu，已跳过")

    if args.jaccard:
        jaccard_ids = jaccard_topk(matrix, query_rows, topk=args.topk)
        np.savez_compressed(
            args.out / f"gt_jaccard_{tier}.npz",
            qids=result["qids"],
            topk_ids=ids[jaccard_ids],
        )
        print(f"  广义 Jaccard 真值: 已写入 gt_jaccard_{tier}.npz（供 E6）")

    if args.e1_csv is not None and args.model:
        upsert_e1_csv(
            args.e1_csv,
            {
                "model": args.model,
                "dim": matrix.shape[1],
                "library": result["library"],
                "queries": result["queries"],
                "positives": result["positives"],
                "mAP": f"{result['mAP']:.4f}",
                "pos_recall@10": f"{result['pos_recall@10']:.4f}",
                "pos_recall@100": f"{result['pos_recall@100']:.4f}",
                "median_first_hit": result["median_first_hit"],
                "elapsed_s": result["elapsed_seconds"],
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            },
        )
        print(f"  E1 表已更新     : {args.e1_csv}")

    meta = {key: value for key, value in result.items() if isinstance(value, (int, float))}
    meta["tier"] = args.tier
    (args.out / f"gt_topk_{tier}_report.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
