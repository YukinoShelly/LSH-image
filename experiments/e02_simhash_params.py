"""E2 (part 1): theoretical parameter grid -- task A-3.

Reads the ground truth produced by ``eval.brute_force`` (contract 16.4) and turns
it into an ``(b, r)`` grid with predicted recall and candidate rate:

    R_hat(b, r) = E_{s ~ F_pos}[1 - (1 - p(s)^r)^b]
    C_hat(b, r) = E_{s ~ F_all}[1 - (1 - p(s)^r)^b]
    p(s)        = 1 - arccos(s) / pi

Deliverable: ``results/params_grid_<tier>.csv`` with columns
``b, r, k_sig, R_hat, C_hat, threshold, feasible`` (handbook A-3), plus the
chosen configuration printed and stored in the JSON report.

Part 2 is the *measured* side: ``experiments/e02_measured.py`` pushes the same
grid through the real B-3 index and B-4 query chain and writes
``results/e02_measured_<tier>.csv``; pass it with ``--measured`` to get the
relative error against the handbook's 10% budget.

Only the ``m = 0`` rows of that file take part in the comparison -- ``R_hat`` and
``C_hat`` model pure banding, with no multi-probe lookups. The probe runs are
reported as their own block, because "how much recall does m buy, and what does it
cost in candidate rate" is the second half of the E2 story.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lsh.params import (
    HANDBOOK_BANDS_GRID,
    HANDBOOK_ROWS_GRID,
    choose_params,
    p_simhash,
    write_params_grid_csv,
)


def load_ground_truth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        missing = {"pos_cos", "all_cos_sample"} - set(data.files)
        if missing:
            raise SystemExit(
                f"{path.name} 缺少 {sorted(missing)}；请先跑 eval.brute_force（契约 16.4）"
            )
        return data["pos_cos"].astype(np.float64), data["all_cos_sample"].astype(np.float64)


def describe(pos_cos: np.ndarray, all_cos: np.ndarray) -> dict:
    return {
        "pos_samples": int(pos_cos.size),
        "pos_mean": float(pos_cos.mean()),
        "pos_p05": float(np.percentile(pos_cos, 5)),
        "pos_p50": float(np.percentile(pos_cos, 50)),
        "pos_p95": float(np.percentile(pos_cos, 95)),
        "all_samples": int(all_cos.size),
        "all_mean": float(all_cos.mean()),
        "all_p95": float(np.percentile(all_cos, 95)),
        "all_p99": float(np.percentile(all_cos, 99)),
    }


def load_measured(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def compare_with_measured(grid: list[dict], measured: list[dict]) -> list[dict]:
    """Join the prediction with the measurement on ``(b, r)`` and compute the error.

    Only ``m = 0`` rows are comparable: ``R_hat``/``C_hat`` model pure banding with
    no multi-probe lookups. Probe runs are summarised separately.
    """
    lookup = {
        (int(row["b"]), int(row["r"])): row
        for row in measured
        if int(row.get("m") or 0) == 0
    }
    merged: list[dict] = []
    for row in grid:
        hit = lookup.get((row["bands"], row["rows"]))
        if hit is None:
            continue
        measured_recall = float(hit["recall"])
        measured_rate = float(hit["cand_rate"])
        recall_error = abs(row["recall"] - measured_recall) / max(measured_recall, 1e-9)
        rate_error = abs(row["candidate_rate"] - measured_rate) / max(measured_rate, 1e-9)
        merged.append(
            {
                "b": row["bands"],
                "r": row["rows"],
                "pred_recall": row["recall"],
                "meas_recall": measured_recall,
                "pred_cand_rate": row["candidate_rate"],
                "meas_cand_rate": measured_rate,
                "recall_rel_error": recall_error,
                "cand_rate_rel_error": rate_error,
                "within_10pct": recall_error <= 0.10 and rate_error <= 0.10,
            }
        )
    return merged


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="E2 第一部分：SimHash 参数理论网格（A-3）")
    parser.add_argument("--gt", type=Path, required=True, help="gt_topk_<tier>.npz（契约 16.4）")
    parser.add_argument("--out", type=Path, required=True, help="结果目录")
    parser.add_argument("--tier", default="S")
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--bands", type=int, nargs="+", default=list(HANDBOOK_BANDS_GRID))
    parser.add_argument("--rows", type=int, nargs="+", default=list(HANDBOOK_ROWS_GRID))
    parser.add_argument("--measured", type=Path, default=None,
                        help="可选：B 产出的实测 CSV（recipe: 见脚本 docstring）")
    args = parser.parse_args(argv)

    pos_cos, all_cos = load_ground_truth(args.gt)
    stats = describe(pos_cos, all_cos)
    print(f"=== 余弦分布（档位 {args.tier}）===")
    print(f"  F_pos : {stats['pos_samples']} 个样本，均值 {stats['pos_mean']:.4f}，"
          f"p05 {stats['pos_p05']:.3f} / p50 {stats['pos_p50']:.3f} / p95 {stats['pos_p95']:.3f}")
    print(f"  F_all : {stats['all_samples']} 个样本，均值 {stats['all_mean']:+.4f}，"
          f"p95 {stats['all_p95']:.4f} / p99 {stats['all_p99']:.4f}")
    print(f"  单比特碰撞概率 p(s)：正例均值 {float(np.mean(p_simhash(pos_cos))):.4f}，"
          f"全体均值 {float(np.mean(p_simhash(all_cos))):.4f}")

    best, grid = choose_params(
        pos_cos, all_cos,
        min_recall=args.min_recall,
        bands_grid=tuple(args.bands),
        rows_grid=tuple(args.rows),
    )

    print()
    print("=== (b, r) 网格（按候选率升序，前 8 行）===")
    print(f"  {'b':>4} {'r':>3} {'k':>5} {'R_hat':>7} {'C_hat':>7} {'feasible':>9}")
    for row in grid[:8]:
        print(f"  {row['bands']:>4} {row['rows']:>3} {row['signature_bits']:>5} "
              f"{row['recall']:>7.4f} {row['candidate_rate']:>7.4f} {str(row['feasible']):>9}")

    if best is None:
        print()
        print(f"=== 没有配置能达到 R_hat >= {args.min_recall}，需要加块数或多探针 ===")
    else:
        print()
        print(f"=== 推荐参数：b={best['bands']}, r={best['rows']}, "
              f"k={best['signature_bits']} ===")
        print(f"  R_hat = {best['recall']:.4f}   C_hat = {best['candidate_rate']:.4f}   "
              f"阈值 t ≈ {best['threshold']:.3f}")

    grid_path = args.out / f"params_grid_{args.tier.lower()}.csv"
    write_params_grid_csv(grid_path, grid)
    print(f"  网格已写入 {grid_path}")

    report = {
        "tier": args.tier,
        "ground_truth": str(args.gt),
        "distribution": stats,
        "min_recall": args.min_recall,
        "best": best,
        "grid_size": len(grid),
    }

    if args.measured is None:
        print()
        print("=== 实测对照：未提供 ===")
        print("  E2 第二部分需要 B-3 建索引 + B-4 查询重排产出实测召回/候选率，")
        print("  再用 --measured 指向那份 CSV。当前只报告理论曲线（不虚构实测值）。")
    else:
        measured = load_measured(args.measured)
        merged = compare_with_measured(grid, measured)
        if not merged:
            raise SystemExit(f"{args.measured} 里没有能与 (b, r) 网格对上的行")
        inside = sum(1 for row in merged if row["within_10pct"])
        print()
        print(f"=== 理论 vs 实测（{len(merged)} 组，误差 ≤10% 的有 {inside} 组）===")
        print(f"  {'b':>4} {'r':>3} {'R_hat':>7} {'R_meas':>7} {'err':>7} "
              f"{'C_hat':>7} {'C_meas':>7} {'err':>7}")
        for row in merged[:8]:
            print(f"  {row['b']:>4} {row['r']:>3} {row['pred_recall']:>7.4f} "
                  f"{row['meas_recall']:>7.4f} {row['recall_rel_error']:>7.1%} "
                  f"{row['pred_cand_rate']:>7.4f} {row['meas_cand_rate']:>7.4f} "
                  f"{row['cand_rate_rel_error']:>7.1%}")
        report["comparison"] = merged
        report["within_10pct"] = inside

        probes = [row for row in measured if int(row.get("m") or 0) > 0]
        if probes:
            print()
            print(f"=== 多探针的实测效果（{len(probes)} 组；理论模型不含探针，故单列）===")
            print(f"  {'b':>4} {'r':>3} {'m':>3} {'R_meas':>8} {'C_meas':>8}")
            for row in sorted(probes, key=lambda item: (int(item["b"]), int(item["r"]),
                                                        int(item["m"]))):
                print(f"  {int(row['b']):>4} {int(row['r']):>3} {int(row['m']):>3} "
                      f"{float(row['recall']):>8.4f} {float(row['cand_rate']):>8.4f}")
            report["probes"] = [
                {"b": int(row["b"]), "r": int(row["r"]), "m": int(row["m"]),
                 "recall": float(row["recall"]), "cand_rate": float(row["cand_rate"])}
                for row in probes
            ]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"e02_params_{args.tier.lower()}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
