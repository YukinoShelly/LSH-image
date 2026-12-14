"""E1: feature selection and its ablations -- task C-8 of the v3.0 handbook.

E1 has two halves:

1. **feature selection** -- brute-force mAP of the three candidates on Holidays,
   which decides the main feature used for the rest of the project;
2. **ablations** -- ``+-whitening``, ``+-multi-scale``, ``+-4-orientation``,
   ``+-alphaQE`` (handbook 6.3).

Rows are written with the unified experiment header of contract 16.5 so that
``figures/make_figs.py`` and the report pick them up without special cases.

Ablations whose inputs do not exist yet are reported as skipped, with the reason
and the command that would produce them -- never silently omitted and never
filled with a guess:

* ``+whitening`` needs ``features/white_<model>_<tier>.parquet`` (B-2);
* ``+multi-scale`` needs a re-extraction with ``--scales`` (C-3, hours of CPU);
* ``+4-orientation`` and ``+alphaQE`` are query-side transforms and belong to the
  retrieval pipeline, not to a library-side feature file.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from eval.brute_force import (
    align_ground_truth,
    evaluate,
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E1 特征选型与消融（C-8）")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="results/ 目录")
    parser.add_argument("--tier", default="S")
    parser.add_argument("--models", nargs="+", default=list(CANDIDATES))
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
    white = find_feature(args.features, "dinov2", tier)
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

    multi = args.features / f"raw_dinov2_{tier.lower()}_multiscale.parquet"
    skipped.append(("+multi-scale",
                    "需要重新提取（features.extract --scales 1.0,0.707,1.414），CPU 约 2-3 小时"))
    skipped.append(("+4-orientation",
                    "查询端变换，属于检索流水线（需 B-4），不在库端特征文件里"))
    skipped.append(("+alphaQE",
                    "查询端扩展，属于检索流水线（需 B-4）"))

    print()
    for name, reason in skipped:
        print(f"  跳过 {name:<22} {reason}")

    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "metrics_e01.csv"
    total = write_unified_csv(target, rows, tier)
    print()
    print(f"=== 已写入 {target}（契约 16.5 统一表头，本次 {len(rows)} 行，文件共 {total} 行）===")

    if rows:
        best = max(rows, key=lambda item: float(item["brute_map"]))
        print(f"  最高 mAP: {best['feature']} = {best['brute_map']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
