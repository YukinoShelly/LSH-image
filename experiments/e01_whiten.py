"""E1 (part 2): does PCA whitening improve retrieval, and does it centre the data?

Handbook section 5.2 asks for the whitening ablation and section 7.2 fixes the
distributed implementation. The transform is learned **only on interference
images** (``group == -1``, i.e. Caltech-256) so the 500 Holidays queries stay
held out -- learning it on Holidays would leak the evaluation set into the
transform.

Two numbers are reported beyond mAP:

* ``mean_cosine_before`` / ``mean_cosine_after`` -- appendix B item 2 warns that
  SimHash is useless without centring; this shows the shared direction being
  removed;
* ``mAP`` before vs after, against the same brute-force ground truth that the
  LSH experiments will later be measured against.

Usage (on the cluster, distributed fit as the handbook requires):

    python -m experiments.e01_whiten --features ~/data/features --model dinov2 \
        --out ~/results/s --spark --master spark://127.0.0.1:7077

Add ``--no-spark`` to fit with the single-process reference implementation and
check that both paths reach the same mAP.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from eval.brute_force import evaluate, load_features
from features.whiten import fit, fit_spark, mean_pairwise_cosine, transform

CSV_FIELDS = [
    "variant", "model", "input_dim", "output_dim", "train_rows",
    "mAP", "pos_recall@10", "pos_recall@100",
    "mean_cosine_before", "mean_cosine_after", "elapsed_s", "finished_at",
]


def upsert_csv(path: Path, row: dict) -> None:
    rows: list[dict] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [existing for existing in csv.DictReader(handle)
                    if existing["variant"] != row["variant"]]
    rows.append(row)
    rows.sort(key=lambda item: -float(item["mAP"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E1 消融：PCA 白化")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--model", default="dinov2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--spark", dest="spark", action="store_true",
                        help="用 Spark 分布式算协方差（手册 7.2）")
    parser.add_argument("--no-spark", dest="spark", action="store_false",
                        help="用单进程参考实现")
    parser.add_argument("--master", default="local[8]")
    parser.add_argument("--partitions", type=int, default=8)
    parser.set_defaults(spark=True)
    args = parser.parse_args(argv)

    started = time.time()
    matrix, ids, groups, is_query = load_features(args.features, args.model)
    baseline_row = args.features.parent.parent / "results" / "s" / "e01_feature_selection.csv"

    train_mask = groups == -1
    if not train_mask.any():
        raise SystemExit("没有干扰图（group=-1），不能用它们训练白化")
    if is_query[train_mask].any():
        raise SystemExit("训练集里混进了查询图，会数据泄漏")
    train = matrix[train_mask]
    print(f"=== {args.model}: 库 {matrix.shape[0]} 张 × {matrix.shape[1]} 维 ===")
    print(f"    白化训练集：干扰图 {train.shape[0]} 张（查询图 0 张），输出 {args.dim} 维")

    before = mean_pairwise_cosine(matrix)
    print(f"    白化前随机对平均余弦 : {before:+.4f}")

    if args.spark:
        from pipeline.spark_runtime import make_context

        sc = make_context(master=args.master, app_name="e01-whiten", threads=args.partitions)
        try:
            pairs = sc.parallelize(
                [(int(i), vector) for i, vector in zip(ids[train_mask], train)],
                args.partitions,
            )
            print(f"    分布式拟合：master={args.master}, partitions={args.partitions}")
            fitted = fit_spark(sc, pairs, dim=args.dim, partitions=args.partitions)
        finally:
            sc.stop()
    else:
        print("    单进程拟合（参考实现）")
        fitted = fit(train, dim=args.dim)

    print(f"    训练样本 {fitted.train_rows} 张 | 输入 {fitted.input_dim} -> 输出 {fitted.output_dim} 维")
    print(f"    特征值范围 {fitted.eigenvalues[0]:.4f} .. {fitted.eigenvalues[-1]:.6f}")

    whitened = transform(matrix, fitted)
    after = mean_pairwise_cosine(whitened)
    print(f"    白化后随机对平均余弦 : {after:+.4f}")

    fitted.save(args.features, f"{args.model}_white{args.dim}")
    target = args.features / f"features_{args.model}_white{args.dim}.npy"
    np.save(target, whitened)
    print(f"    白化特征已写入 {target} ({whitened.shape}, {target.stat().st_size / 1e6:.1f} MB)")

    print("=== 暴力检索（与 E1 基线同一口径）===")
    result = evaluate(whitened, ids, groups, is_query)
    print(f"    mAP           : {result['mAP']:.4f}")
    print(f"    PosRecall@10  : {result['pos_recall@10']:.4f}")
    print(f"    PosRecall@100 : {result['pos_recall@100']:.4f}")

    row = {
        "variant": f"{args.model}_white{args.dim}",
        "model": args.model,
        "input_dim": fitted.input_dim,
        "output_dim": fitted.output_dim,
        "train_rows": fitted.train_rows,
        "mAP": f"{result['mAP']:.4f}",
        "pos_recall@10": f"{result['pos_recall@10']:.4f}",
        "pos_recall@100": f"{result['pos_recall@100']:.4f}",
        "mean_cosine_before": f"{before:+.4f}",
        "mean_cosine_after": f"{after:+.4f}",
        "elapsed_s": round(time.time() - started, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    upsert_csv(args.out / "e02_whitening.csv", row)
    (args.out / f"whitening_{args.model}_white{args.dim}_report.json").write_text(
        json.dumps({"fitted": fitted.to_dict(), "result": {
            key: value for key, value in result.items() if not key.startswith("_")
            and not isinstance(value, np.ndarray)
        }}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if baseline_row.is_file():
        with baseline_row.open(encoding="utf-8", newline="") as handle:
            for existing in csv.DictReader(handle):
                if existing["model"] == args.model:
                    delta = result["mAP"] - float(existing["mAP"])
                    print(f"=== 对比 E1 基线 {existing['model']}: "
                          f"{existing['mAP']} -> {result['mAP']:.4f}  (Δ {delta:+.4f}) ===")
                    break
    print(f"    结果已写入 {args.out / 'e02_whitening.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
