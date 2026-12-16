"""E1: feature selection and its ablations -- task C-8 of the v3.0 handbook.

E1 has two halves:

1. **feature selection** -- brute-force mAP of the three candidates on Holidays,
   which decides the main feature used for the rest of the project;
2. **ablations** -- ``+-whitening``, ``+-multi-scale``, ``+-4-orientation``,
   ``+-alphaQE`` (handbook 6.3).

Rows are written with the unified experiment header of contract 16.5 so that
``figures/make_figs.py`` and the report pick them up without special cases.

Use --multiscale for independently extracted gallery vectors and --four-rotations
for packed query images. Alpha-QE uses the single-scale raw gallery.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

from eval.metrics import average_precision

import numpy as np

from eval.brute_force import (
    align_ground_truth,
    evaluate,
    positives_for,
    load_feature_matrix,
    load_ground_truth,
)

UNIFIED_FIELDS = [
    "exp", "tier", "algo", "feature", "b", "r", "m", "k_sig", "seed", "n_parts", "workers",
    "brute_map", "lsh_map", "map_loss", "recall_at_100", "cand_rate",
    "pred_recall", "pred_cand_rate", "stage_time_s", "shuffle_read_bytes",
    "shuffle_write_bytes", "notes",
]

CANDIDATES = ("dinov2", "clip", "resnet50")


def write_unified_csv(target: Path, rows: list[dict], tier: str) -> int:
    """Merge rows into the tier-keyed 16.5 CSV.

    Handbook §8.9 names the file ``results/metrics_<exp>.csv`` without a tier in
    the filename, and 16.5 carries ``tier`` as a column — so a run for one tier
    replaces only that tier's rows and leaves the others intact.
    """
    kept: list[dict] = []
    if target.is_file():
        with target.open(encoding="utf-8", newline="") as handle:
            kept = [row for row in csv.DictReader(handle) if row.get("tier") != tier]
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=UNIFIED_FIELDS,
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for entry in kept + rows:
            writer.writerow({key: entry.get(key, "") for key in UNIFIED_FIELDS})
    return len(kept) + len(rows)


def find_feature(directory: Path, model: str, tier: str) -> Path | None:
    """Prefer the contract file ``raw_<model>_<tier>.parquet``, fall back to ``.npy``."""
    contract = directory / f"raw_{model}_{tier.lower()}.parquet"
    if contract.is_file():
        return contract
    for candidate in (directory / f"features_{model}.npy", directory / f"features_{model}_white256.npy"):
        if candidate.is_file():
            return candidate
    return None


def row(exp: str, tier: str, algo: str, feature: str, mAP: float,
        pos_recall_100: float, elapsed: float, notes: str = "") -> dict:
    return {
        "exp": exp,
        "tier": tier,
        "algo": algo,
        "feature": feature,
        "brute_map": f"{mAP:.4f}",
        "recall_at_100": f"{pos_recall_100:.4f}",
        "stage_time_s": f"{elapsed:.1f}",
        "notes": notes,
    }


def query_scores(matrix, query_rows, *, orientations=None, topn=3, alpha=3.0):
    """One independent query transformation at a time. Exclude self in both passes."""
    vectors = matrix[query_rows]
    if orientations is not None:
        if orientations.shape != (len(query_rows), 4, matrix.shape[1]):
            raise ValueError("four aligned views required for every query")
        scores = (orientations @ matrix.T).max(axis=1)
    else:
        if not 0 < topn < len(matrix) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("invalid QE parameters")
        initial = vectors @ matrix.T
        initial[np.arange(len(query_rows)), query_rows] = -np.inf
        top = np.argsort(-initial, axis=1, kind="stable")[:, :topn]
        weights = np.maximum(0, np.take_along_axis(initial, top, axis=1)) ** alpha
        expanded = vectors + (matrix[top] * weights[..., None]).sum(axis=1)
        expanded /= np.maximum(np.linalg.norm(expanded, axis=1, keepdims=True), 1e-12)
        scores = expanded @ matrix.T
    scores[np.arange(len(query_rows)), query_rows] = -np.inf
    return scores


def query_views(parquet, query_ids, threads):
    import pyarrow.parquet as pq
    import torch
    from features.extract import _to_image, build_model, encode_orientations

    torch.set_num_threads(threads)
    spec = build_model("dinov2")
    paths = sorted(parquet.rglob("*.parquet")) if parquet.is_dir() else [parquet]
    wanted = set(map(int, query_ids))
    images = {}
    for path in paths:
        if not wanted.intersection(pq.read_table(path, columns=["id"])["id"].to_pylist()):
            continue
        for batch in pq.ParquetFile(path).iter_batches(columns=["id", "bytes"], batch_size=64):
            for entry in batch.to_pylist():
                if entry["id"] in wanted:
                    images[entry["id"]] = entry["bytes"]
    if images.keys() != wanted:
        raise ValueError("missing packed query images")
    return np.concatenate([
        encode_orientations([_to_image(images[i]) for i in query_ids[start:start + 8]], spec, [224])
        for start in range(0, len(query_ids), 8)
    ])


def query_metrics(scores, query_rows, ids, groups):
    aps, recalls = [], []
    for query, scores_row in zip(query_rows, scores):
        positives = positives_for(query, groups, ids)
        ranked = ids[np.argsort(-scores_row, kind="stable")[:-1]]
        aps.append(average_precision(ranked, positives))
        recalls.append(np.isin(positives, ranked[:100]).mean())
    return float(np.mean(aps)), float(np.mean(recalls))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E1 特征选型与消融（C-8）")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="results/ 目录")
    parser.add_argument("--tier", default="S")
    parser.add_argument("--models", nargs="+", default=list(CANDIDATES))
    parser.add_argument("--multiscale", type=Path)
    parser.add_argument("--four-rotations", type=Path, metavar="IMAGE_PARQUET")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--qe-topn", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=3.)
    parser.add_argument("--merge", action="store_true",
                        help="仅更新本次实际测量的特征，保留同档其他模型的历史行")
    args = parser.parse_args(argv)

    gt_ids, gt_groups, gt_is_query = load_ground_truth(args.ground_truth)
    tier = args.tier.upper()
    rows: list[dict] = []
    skipped: list[tuple[str, str]] = []

    print(f"=== E1 特征选型（档位 {tier}）===")
    for model in args.models:
        path = find_feature(args.features, model, tier)
        if path is None:
            skipped.append((model, f"缺少 {model} 的特征（先跑 features.extract）"))
            continue
        matrix, ids = load_feature_matrix(path)
        groups, is_query = align_ground_truth(ids, gt_ids, gt_groups, gt_is_query)
        result = evaluate(matrix, ids, groups, is_query)
        label = f"{model}" if path.suffix == ".parquet" else path.stem.replace("features_", "")
        print(f"  {label:<26} mAP {result['mAP']:.4f}  "
              f"PosRecall@100 {result['pos_recall@100']:.4f}  "
              f"({matrix.shape[1]} 维)")
        rows.append(row("e01", tier, "feature", label, result["mAP"],
                        result["pos_recall@100"], result["elapsed_seconds"],
                        notes=f"{matrix.shape[1]}-d, {Path(path).name}"))

    # ---- ablations -------------------------------------------------------
    print("=== E1 消融 ===")
    raw = args.features / f"raw_dinov2_{tier.lower()}.parquet"
    white_candidates = [args.features / f"features_dinov2_white256.npy",
                        args.features / f"white_dinov2_{tier.lower()}.parquet"]
    white_path = next((path for path in white_candidates if path.is_file()), None)
    if white_path is not None:
        matrix, ids = load_feature_matrix(white_path)
        groups, is_query = align_ground_truth(ids, gt_ids, gt_groups, gt_is_query)
        result = evaluate(matrix, ids, groups, is_query)
        print(f"  {'dinov2+whitening':<26} mAP {result['mAP']:.4f}  "
              f"PosRecall@100 {result['pos_recall@100']:.4f}  ({matrix.shape[1]} 维)")
        rows.append(row("e01", tier, "ablation", "dinov2+whitening", result["mAP"],
                        result["pos_recall@100"], result["elapsed_seconds"],
                        notes="PCA whitening learned on interference only (B-2)"))
    else:
        skipped.append(("+whitening", "缺少白化特征：python -m features.whiten --spark"))

    multi = args.multiscale or args.features / f"raw_dinov2_{tier.lower()}_multiscale.parquet"
    if raw.is_file():
        matrix, ids = load_feature_matrix(raw)
        groups, is_query = align_ground_truth(ids, gt_ids, gt_groups, gt_is_query)
        queries = np.flatnonzero(is_query)
        if multi.is_file():
            vectors, other_ids = load_feature_matrix(multi)
            if not np.array_equal(np.sort(ids), np.sort(other_ids)):
                raise ValueError("multi-scale gallery differs from baseline")
            g, q = align_ground_truth(other_ids, gt_ids, gt_groups, gt_is_query)
            result = evaluate(vectors, other_ids, g, q)
            rows.append(row("e01", tier, "ablation", "dinov2+multi-scale", result["mAP"],
                            result["pos_recall@100"], result["elapsed_seconds"], multi.name))
        elif args.multiscale:
            parser.error(f"缺少指定的多尺度文件 {multi}")
        else:
            skipped.append(("+multi-scale", "需提供 --multiscale"))
        for variant in ("4-orientation", "alphaQE"):
            started = time.perf_counter()
            if variant == "4-orientation":
                if not args.four_rotations:
                    skipped.append((variant, "需提供 --four-rotations 图像目录"))
                    continue
                views = query_views(args.four_rotations, ids[queries], args.threads)
                scores = query_scores(matrix, queries, orientations=views)
                notes = "max similarity over 0/90/180/270 degrees"
            else:
                scores = query_scores(matrix, queries, topn=args.qe_topn, alpha=args.alpha)
                notes = f"n={args.qe_topn}, alpha={args.alpha:g}, positive cosine"
            ap, recall = query_metrics(scores, queries, ids, groups)
            rows.append(row("e01", tier, "ablation", f"dinov2+{variant}", ap, recall,
                            time.perf_counter() - started, notes))
            print(variant, ap, recall)
    else:
        skipped.append(("DINOv2 消融", "缺少原始单尺度向量"))

    print()
    for name, reason in skipped:
        print(f"  跳过 {name:<22} {reason}")

    if not rows:
        parser.error("没有可评测的特征，保留已有结果")
    args.out.mkdir(parents=True, exist_ok=True)
    # Keep development runs outside the official S/M/L experiment table.
    target = args.out / ("e01_ablation_mini.csv" if tier == "MINI" else "metrics_e01.csv")
    if args.merge and target.is_file():
        measured = {r["feature"] for r in rows}
        with target.open(encoding="utf-8", newline="") as handle:
            rows.extend(r for r in csv.DictReader(handle)
                        if r["tier"] == tier and r["feature"] not in measured)
    total = write_unified_csv(target, rows, tier)
    print()
    print(f"=== 已写入 {target}（契约 16.5 统一表头，本次 {len(rows)} 行，文件共 {total} 行）===")

    if rows:
        best = max(rows, key=lambda item: float(item["brute_map"]))
        print(f"  最高 mAP: {best['feature']} = {best['brute_map']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
