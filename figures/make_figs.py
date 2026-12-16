"""Generate every report figure from the CSVs in ``results/`` -- task C-7.

Handbook v3.0 is explicit that no figure is drawn by hand: each one is produced
here from a CSV, and the file names match the figure numbers used in the report.
The script is deliberately tolerant: a figure whose CSV does not exist yet is
skipped with a message, so it can be re-run after every experiment.

E3 shows multi-probe tradeoffs and E7 separates official transformations from local controls.
E4, E5, E8 and E11 use the Spark pipeline experiment outputs.

Additional sources:

===========  =====================================================  ==========================
figure       source                                                 content
===========  =====================================================  ==========================
``fig_e1``   ``results/*/e01_feature_*.csv``                       mAP per feature / ablation
``fig_e1b``  ``results/*/e01_feature_selection.csv``              raw mAP table (any model)
``fig_white````results/*/e02_whitening.csv``                      whitening effect
``fig_s``    ``results/*/params_grid_*.csv``                      S-curve: R_hat vs C_hat
``fig_s``    ``results/*/e02_measured_*.csv``                     加实测点（若已跑 E2 实测）
===========  =====================================================  ==========================
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")               # headless: the VM has no display
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def gather(pattern: str, results: Path) -> list[Path]:
    return sorted(results.rglob(pattern))


def fig_e1(results: Path, out: Path) -> list[Path]:
    """Separate galleries: a MINI score must never be compared with S or M."""
    rows = [r for pattern in ("metrics_e01*.csv", "e01_feature_*.csv", "e01_ablation_mini.csv")
            for path in gather(pattern, results) for r in read_rows(path)
            if r.get("feature") and r.get("brute_map")]
    paths = []
    for tier in sorted({r["tier"] for r in rows}):
        data = sorted((r for r in rows if r["tier"] == tier), key=lambda r: -float(r["brute_map"]))
        fig, ax = plt.subplots(figsize=(8.8, .58 * len(data) + 1.6))
        labels = [r["feature"] for r in data]
        values = [float(r["brute_map"]) for r in data]
        bars = ax.barh(labels, values, color=["#195986" if r["algo"] == "feature" else "#218577"
                                             for r in data], height=.64)
        ax.bar_label(bars, fmt="%.4f", padding=5)
        ax.set(xlim=(0, 1.12), xticks=[0, .2, .4, .6, .8, 1], xlabel="Holidays mAP",
               title=f"E1   Feature selection and ablations  /  {tier}")
        ax.invert_yaxis()
        suffix = "" if tier == "S" else "_" + tier.lower()
        path = out / f"fig_e1_feature_map{suffix}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def fig_e03(results: Path, out: Path) -> list[Path]:
    paths = []
    unified = results / "metrics_e03.csv"
    inputs = [unified] if unified.exists() else gather("metrics_e03_*.csv", results)
    by_tier = {}
    for path in inputs:
        for row in read_rows(path):
            by_tier.setdefault(row["tier"].lower(), []).append(row)
    for tier, data in by_tier.items():
        if not data:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
        for ax, (metric, title) in zip(axes, [("lsh_map", "Retrieval mAP"),
                                               ("recall_at_100", "Recall@100"),
                                               ("cand_rate", "Candidate rate")]):
            for b, r in sorted({(v["b"], v["r"]) for v in data}):
                rows = sorted((v for v in data if (v["b"], v["r"]) == (b, r)), key=lambda v: int(v["m"]))
                ax.plot([int(v["m"]) for v in rows], [float(v[metric]) for v in rows],
                        marker="o", label=f"b={b}, r={r}")
            ax.set(xlabel="Extra probes per band", xticks=[0, 1, 2], title=title)
            ax.grid(axis="y", alpha=.25)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, .11, 1, 1))
        target = out / f"fig_e03_probes_{tier}.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        paths.append(target)
    return paths


def fig_e07(results: Path, out: Path) -> list[Path]:
    paths = []
    titles = {"strong": "Strong / Copydays", "control_crop": "Crop / local control",
              "control_jpeg": "JPEG / local control", "crop": "Crop / Copydays", "jpeg": "JPEG / Copydays"}
    for path in gather("e07_pr_copydays.csv", results):
        rows = read_rows(path)
        attacks = [key for key in titles if any(r["attack"] == key for r in rows)]
        if not attacks:
            continue
        fig, axes = plt.subplots(1, len(attacks), figsize=(4 * len(attacks), 4.2), squeeze=False)
        for key, ax in zip(attacks, axes[0]):
            for method, style, color in (("pHash-MIH", "-", "#205785"), ("SimHash", "-", "#d87327"),
                                         ("union", "--", "#15816e")):
                data = [r for r in rows if r["attack"] == key and r["method"] == method and r["precision"]]
                ax.plot([float(r["recall"]) for r in data], [float(r["precision"]) for r in data],
                        style, label=method, color=color, lw=2, marker=".", ms=3)
            ax.axhline(.95, lw=.9, color="#70787b", ls=":")
            ax.set(xlabel="Recall", xlim=(-.02, 1.03), ylim=(-.02, 1.03), title=titles[key])
            ax.grid(alpha=.20)
        axes[0][0].set_ylabel("Precision")
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
        fig.tight_layout(rect=(0, .11, 1, 1))
        target = out / "fig_e07_pr_copydays.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        paths.append(target)
    return paths


def fig_e1b(results: Path, out: Path) -> list[Path]:
    """The older feature-selection table (kept for continuity with earlier runs)."""
    paths = gather("e01_feature_selection.csv", results)
    if not paths:
        print("  跳过 fig_e1b：没有 e01_feature_selection.csv")
        return []
    rows = read_rows(paths[-1])
    rows.sort(key=lambda item: -float(item["mAP"]))
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.bar([row["model"] for row in rows], [float(row["mAP"]) for row in rows], color="#4f8f5f")
    axis.set_ylabel("mAP")
    axis.set_ylim(0, 1.0)
    for position, row in enumerate(rows):
        axis.text(position, float(row["mAP"]) + 0.01, row["mAP"], ha="center", fontsize=9)
    axis.set_title("E1 brute-force mAP by feature")
    target = out / "fig_e1b_feature_selection.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def fig_white(results: Path, out: Path) -> list[Path]:
    """Whitening: mAP before/after plus the random-pair cosine drop."""
    paths = gather("e02_whitening.csv", results)
    if not paths:
        print("  跳过 fig_white：没有 e02_whitening.csv")
        return []
    row = read_rows(paths[-1])[-1]
    before_cos = float(row["mean_cosine_before"])
    after_cos = float(row["mean_cosine_after"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    left.bar(["before", "after"], [before_cos, after_cos], color=["#a06060", "#4f8f5f"])
    left.set_title("random-pair cosine")
    left.axhline(0, color="black", linewidth=0.8)
    for position, value in enumerate((before_cos, after_cos)):
        left.text(position, value, f"{value:+.4f}", ha="center",
                  va="bottom" if value >= 0 else "top", fontsize=9)
    left.set_ylabel("cosine")

    base = None
    for candidate in gather("e01_feature_selection.csv", results):
        for entry in read_rows(candidate):
            if entry["model"] == "dinov2":
                base = float(entry["mAP"])
    values = [value for value in (base, float(row["mAP"])) if value is not None]
    names = ["dinov2", f"white{row['output_dim']}-d"][-len(values):]
    right.bar(names, values, color=["#7f7fbf", "#4f8f5f"])
    right.set_ylim(0, 1.0)
    right.set_title("mAP before/after whitening")
    for position, value in enumerate(values):
        right.text(position, value + 0.01, f"{value:.4f}", ha="center", fontsize=9)
    target = out / "fig_whitening.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def _measured_for(results: Path, grid_path: Path) -> Path | None:
    """Find the ``e02_measured_<tier>.csv`` that belongs to a ``params_grid_<tier>``."""
    tier = grid_path.stem.rsplit("_", 1)[-1]
    for candidate in gather(f"e02_measured_{tier}.csv", results):
        return candidate
    return None


def fig_s_curve(results: Path, out: Path) -> list[Path]:
    """S-curve: predicted recall against predicted candidate rate for every (b, r).

    When ``experiments/e02_measured.py`` has run, the same configurations are
    overlaid at their *measured* coordinates -- the visual form of the handbook's
    "theoretical prediction error <= 10%" acceptance criterion.
    """
    paths = gather("params_grid_*.csv", results)
    if not paths:
        print("  跳过 fig_s：没有 params_grid_*.csv")
        return []
    written = []
    for path in paths:
        rows = read_rows(path)
        figure, axis = plt.subplots(figsize=(6.4, 4.4))
        for row in rows:
            rate = float(row["C_hat"])
            recall = float(row["R_hat"])
            feasible = row["feasible"].strip().lower() == "true"
            axis.scatter(rate, recall, color="#4f8f5f" if feasible else "#a06060",
                         marker="o" if feasible else "x")
            axis.annotate(f"({row['b']},{row['r']})", (rate, recall),
                          textcoords="offset points", xytext=(4, 3), fontsize=7)

        handles = [
            Line2D([], [], marker="o", linestyle="", color="#4f8f5f",
                   label="theory, feasible"),
            Line2D([], [], marker="x", linestyle="", color="#a06060",
                   label="theory, infeasible"),
        ]
        measured = _measured_for(results, path)
        if measured is not None:
            points = [row for row in read_rows(measured) if int(row.get("m") or 0) == 0]
            if points:
                axis.scatter([float(row["cand_rate"]) for row in points],
                             [float(row["recall"]) for row in points],
                             marker="s", s=30, facecolors="none", edgecolors="#202080")
                handles.append(Line2D([], [], marker="s", linestyle="", markersize=6,
                                      markerfacecolor="none", markeredgecolor="#202080",
                                      label="measured (m=0)"))
            probes = [row for row in read_rows(measured) if int(row.get("m") or 0) > 0]
            if probes:
                axis.scatter([float(row["cand_rate"]) for row in probes],
                             [float(row["recall"]) for row in probes],
                             marker="^", s=26, color="#8b5a2b", alpha=0.8)
                handles.append(Line2D([], [], marker="^", linestyle="", color="#8b5a2b",
                                      label="measured (m>0)"))
        if len(handles) > 2:
            axis.legend(handles=handles, fontsize=7, loc="lower right")

        axis.axhline(0.95, color="black", linestyle="--", linewidth=0.8)
        axis.axvline(0.05, color="#8888cc", linestyle=":", linewidth=0.8)
        axis.text(0.052, 0.05, "candidate-rate target 5%", fontsize=7, color="#8888cc")
        axis.text(0.002, 0.955, "recall target 0.95", fontsize=7)
        axis.set_xscale("log")
        axis.set_xlabel("candidate rate C (log)")
        axis.set_ylabel("recall R")
        axis.set_ylim(0, 1.05)
        axis.set_title(f"E2 Pareto front, theory vs measured ({path.stem})", fontsize=9)
        target = out / f"fig_s_curve_{path.stem}.png"
        figure.tight_layout()
        figure.savefig(target, dpi=150)
        plt.close(figure)
        written.append(target)
    return written


def fig_skew(results: Path, out: Path) -> list[Path]:
    """E8: the bucket-size long tail, and what governing it costs in recall.

    Left panel -- how many buckets of each size, log-log, one line per family.
    Right panel -- cumulative share of all candidate pairs contributed by buckets
    of at least that size, which is the shape E8 exists to show: for MinHash 5.8%
    of the buckets produce 97.6% of the pairs, while SimHash is almost flat.

    Both panels come from ``e08_bucket_tail_*.csv``; the recall panel needs
    ``e08_skew_*.csv`` and is drawn as a third panel when that file exists.
    """
    tails: dict[str, dict[int, tuple[int, float]]] = {}
    for path in gather("e08_bucket_tail_*.csv", results):
        for row in read_rows(path):
            algo = row.get("algo")
            if not algo:
                continue
            size = int(row["size"])
            tails.setdefault(algo, {})[size] = (int(row["buckets"]), float(row["pair_pct"]))
    if not tails:
        print("  跳过 fig_skew：还没有 e08_bucket_tail_*.csv（先跑 experiments.e08_skew）")
        return []

    cost_rows: list[dict] = []
    for path in gather("e08_skew_*.csv", results):
        cost_rows.extend(row for row in read_rows(path) if row.get("mode"))

    figure, axes = plt.subplots(1, 3 if cost_rows else 2, figsize=(14 if cost_rows else 10, 3.8))
    colors = {"minhash": "#c0392b", "simhash": "#2471a3", "mih": "#1e8449"}

    for algo, sizes in sorted(tails.items()):
        ordered = sorted(sizes)
        color = colors.get(algo, "#555555")
        axes[0].plot(ordered, [sizes[size][0] for size in ordered],
                     label=algo, color=color, linewidth=1.4)
        axes[1].plot(ordered, [sizes[size][1] for size in ordered],
                     label=algo, color=color, linewidth=1.4)

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("bucket size (images)")
    axes[0].set_ylabel("number of buckets (log)")
    axes[0].set_title("E8 bucket-size long tail", fontsize=9)
    axes[0].legend(fontsize=7)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("bucket size at least (images)")
    axes[1].set_ylabel("cumulative % of candidate pairs")
    axes[1].set_title("Pairs contributed by the large buckets", fontsize=9)
    for cap in (200, 500, 1000):
        axes[1].axvline(cap, color="#aaaaaa", linestyle=":", linewidth=0.8)
        axes[1].text(cap, 4, f"M={cap}", fontsize=6, rotation=90, color="#888888")
    axes[1].legend(fontsize=7, loc="lower left")

    if cost_rows:
        for algo in sorted({row["algo"] for row in cost_rows}):
            subset = [row for row in cost_rows if row["algo"] == algo]
            baseline = next((float(row["edges"]) for row in subset if row["mode"] == "none"), None)
            color = colors.get(algo, "#555555")
            for mode, marker in (("truncate", "o"), ("split", "^")):
                points = [row for row in subset
                          if row["mode"] == mode and row["recall_vs_none"] != ""]
                if not points:
                    continue
                points.sort(key=lambda row: int(row["candidates"]))
                axes[2].plot([int(row["candidates"]) for row in points],
                             [float(row["recall_vs_none"]) for row in points],
                             marker=marker, color=color,
                             label=f"{algo} {mode}", linewidth=1.0, markersize=5)
            if baseline:
                axes[2].axhline(1.0, color=color, linestyle="--", linewidth=0.7, alpha=0.5)
        axes[2].set_xscale("log")
        axes[2].set_xlabel("candidate pairs kept (log)")
        axes[2].set_ylabel("recall vs mode=none")
        axes[2].set_title("Cost of governing (E8)", fontsize=9)
        axes[2].legend(fontsize=6, loc="lower right")
        axes[2].set_ylim(0, 1.05)

    target = out / "fig_e8_skew.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def fig_e11(results: Path, out: Path) -> list[Path]:
    """E11: cluster purity against tau, and rounds against graph diameter.

    The right panel is the claim B-6 rests on: handbook 8.8's loop runs until
    nothing changes, and after k rounds a vertex holds the minimum within k hops,
    so the number of rounds tracks the diameter.  If those two lines diverge the
    label propagation is either stopping early or doing extra work.
    """
    rows: list[dict] = []
    for path in gather("e11_cc_*.csv", results):
        rows.extend(row for row in read_rows(path) if row.get("threshold"))
    if not rows:
        print("  跳过 fig_e11：还没有 e11_cc_*.csv（先跑 experiments.e11_cc）")
        return []

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for algo in sorted({row["algo"] for row in rows}):
        subset = sorted((row for row in rows if row["algo"] == algo),
                        key=lambda row: float(row["threshold"]))
        thresholds = [float(row["threshold"]) for row in subset]
        axes[0].plot(thresholds, [float(row["purity_multi"]) for row in subset],
                     marker="o", label=f"{algo} (size>=2 clusters)")
        axes[0].plot(thresholds, [float(row["purity_all"]) for row in subset],
                     marker="s", linestyle="--", alpha=0.6,
                     label=f"{algo} (all clusters)")

        diameters = [float(row["diameter"]) for row in subset]
        rounds = [float(row["iterations"]) for row in subset]
        axes[1].plot(diameters, rounds, marker="o", linestyle="",
                     label=algo)
        if diameters:
            span = [0, max(diameters) + 1]
            axes[1].plot(span, [value + 1 for value in span], linestyle=":",
                         color="#aaaaaa", linewidth=1.0)
            axes[1].plot(span, span, linestyle="-", color="#dddddd", linewidth=1.0)

    axes[0].set_xlabel("cosine threshold tau")
    axes[0].set_ylabel("cluster purity")
    axes[0].set_title("E11 purity vs tau (chaining at low tau)", fontsize=9)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=6)

    axes[1].set_xlabel("graph diameter")
    axes[1].set_ylabel("rounds to converge")
    axes[1].set_title("Rounds track the diameter (+1 to notice)", fontsize=9)
    axes[1].legend(fontsize=7)

    target = out / "fig_e11_cc.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def fig_e05(results: Path, out: Path) -> list[Path]:
    """E5: speedup and parallel efficiency against the partition count.

    The x axis is the partition count, which is what makes the flat part of the
    curve interpretable: below ``workers x cores-per-worker`` partitions there are
    not enough tasks to fill the second worker, so efficiency collapses even
    though the partition count is the only thing that changed.
    """
    rows: list[dict] = []
    for path in gather("e05_parallelism_*.csv", results):
        rows.extend(row for row in read_rows(path) if row.get("partitions"))
    if not rows:
        print("  跳过 fig_e05：还没有 e05_parallelism_*.csv（先跑 experiments.e05_parallelism）")
        return []

    groups = sorted({(row["algo"], int(row["workers"])) for row in rows})
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for algo, workers in groups:
        subset = sorted((row for row in rows if row["algo"] == algo and int(row["workers"]) == workers),
                        key=lambda row: int(row["partitions"]))
        partitions = [int(row["partitions"]) for row in subset]
        label = f"{algo}, {workers} worker(s)"
        marker = "s" if algo == "minhash" else "o"
        axes[0].plot(partitions, [float(row["speedup"]) for row in subset],
                     marker=marker, label=label)
        axes[1].plot(partitions, [float(row["efficiency"]) for row in subset],
                     marker=marker, label=label)

    axes[0].axhline(1.0, color="#bbbbbb", linestyle=":", linewidth=1.0)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("partitions")
    axes[0].set_ylabel("speedup  T_1 / T_p")
    axes[0].set_title("E5 speedup vs partitions", fontsize=9)
    axes[0].legend(fontsize=7)

    axes[1].axhline(1.0, color="#bbbbbb", linestyle=":", linewidth=1.0)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel("partitions")
    axes[1].set_ylabel("efficiency  T_1 / (p * T_p)")
    axes[1].set_title("E5 parallel efficiency", fontsize=9)
    axes[1].set_ylim(0, 1.1)
    axes[1].legend(fontsize=7)

    target = out / "fig_e05_parallelism.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def fig_e04(results: Path, out: Path) -> list[Path]:
    """E4: runtime and shuffle bytes against scale, on log-log axes.

    Both panels carry a reference line through the smallest point with slope 1,
    because the question E4 asks is not "does cost grow" but "does it grow
    *linearly*".  A curve above the line means superlinear cost, below means
    fixed overhead is being amortised.  The real S point and the synthetic points
    are drawn with different markers: they are not the same data, and the whole
    reason the real point is kept is to show whether they agree.
    """
    rows: list[dict] = []
    for path in gather("e04_scale_*.csv", results):
        rows.extend(row for row in read_rows(path) if row.get("records"))
    if not rows:
        print("  跳过 fig_e04：还没有 e04_scale_*.csv（先跑 experiments.e04_scale）")
        return []

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    ticks = sorted({int(r["records"]) for r in rows if r["source"] == "synth"})
    if ticks:
        for ax in axes:
            ax.set_xticks(ticks, labels=[f"{v / 1000:g}k" for v in ticks])
            ax.minorticks_off()
    for source, marker in (("real", "o"), ("synth", "^")):
        subset = sorted((row for row in rows if row["source"] == source),
                        key=lambda row: int(row["records"]))
        if not subset:
            continue
        records = [int(row["records"]) for row in subset]
        axes[0].plot(records, [float(row["median_s"]) for row in subset],
                     marker=marker, label=f"{source} (runtime)")
        axes[1].plot(records, [float(row["shuffle_write_bytes"]) / 1e6 for row in subset],
                     marker=marker, label=f"{source} (shuffle write)")

    base = min(rows, key=lambda row: int(row["records"]))
    base_records = int(base["records"])
    span = [base_records, max(int(row["records"]) for row in rows) * 1.15]
    slope_seconds = float(base["median_s"]) / base_records
    axes[0].plot(span, [value * slope_seconds for value in span],
                 linestyle=":", color="#999999", linewidth=1.0, label="linear reference")
    base_bytes = float(base["shuffle_write_bytes"]) / 1e6
    axes[1].plot(span, [value * base_bytes / base_records for value in span],
                 linestyle=":", color="#999999", linewidth=1.0, label="linear reference")

    axes[0].set_xlabel("records (log)")
    axes[0].set_ylabel("index build, median seconds (log)")
    axes[0].set_title("E4 runtime vs scale", fontsize=9)
    axes[0].legend(fontsize=6)

    axes[1].set_xlabel("records (log)")
    axes[1].set_ylabel("shuffle write, MB (log)")
    axes[1].set_title("E4 shuffle bytes vs scale", fontsize=9)
    axes[1].legend(fontsize=6)

    target = out / "fig_e04_scale.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def fig_e10(results: Path, out: Path) -> list[Path]:
    """E10: rerank cost of the two modes against the library size.

    The left panel is the cost itself (median seconds per mode, log x because the
    ladder is 32k..160k); the right panel is the ratio ``broadcast / join`` with the
    y=1 line drawn in -- where the curve crosses 1 is the crossover the handbook
    asks E10 for.  Real and synthetic points are drawn with different markers so a
    reader can see whether the synthetic ladder is representative.
    """
    rows: list[dict] = []
    for path in gather("e10_rerank_*.csv", results):
        rows.extend(row for row in read_rows(path) if row.get("rerank"))
    if not rows:
        print("  跳过 fig_e10：还没有 e10_rerank_*.csv（先跑 experiments.e10_rerank_mode）")
        return []

    pairs: dict[tuple, dict] = {}
    for row in rows:
        # Grouped by (source, partitions): the @P32 point shares its record count
        # with synth-160k and is only distinguishable by its partition count.
        key = (row["source"], int(row.get("partitions") or 0))
        pairs.setdefault(key, {})[row["rerank"]] = row
    points = []
    for (source, partitions), modes in pairs.items():
        if "broadcast" not in modes or "join" not in modes:
            continue
        points.append({
            "source": source,
            "partitions": partitions,
            "label": modes["broadcast"]["label"],
            "records": int(modes["broadcast"]["records"]),
            "broadcast": float(modes["broadcast"]["median_s"]),
            "join": float(modes["join"]["median_s"]),
        })
    if not points:
        print("  跳过 fig_e10：csv 里没有成对的 broadcast / join 行")
        return []
    points.sort(key=lambda item: item["records"])

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    base_partitions = min(point["partitions"] for point in points)
    groups = [("real", base_partitions, "o", "real"),
              ("synth", base_partitions, "s", f"synth P={base_partitions}")]
    for source, partitions in sorted({(p["source"], p["partitions"]) for p in points}):
        if partitions == base_partitions:
            continue
        groups.append((source, partitions, "^", f"{source} P={partitions}"))
    for source, partitions, marker, name in groups:
        subset = [p for p in points if p["source"] == source and p["partitions"] == partitions]
        if not subset:
            continue
        axes[0].plot([p["records"] for p in subset], [p["broadcast"] for p in subset],
                     marker=marker, label=f"{name} · broadcast")
        axes[0].plot([p["records"] for p in subset], [p["join"] for p in subset],
                     marker=marker, linestyle="--", label=f"{name} · join")
        ratios = [p["broadcast"] / p["join"] if p["join"] else None for p in subset]
        axes[1].plot([p["records"] for p in subset], ratios, marker=marker, label=name)

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("library records (log)")
    axes[0].set_ylabel("rerank stage, median seconds (log)")
    axes[0].set_title("E10 rerank cost: broadcast vs join", fontsize=9)
    axes[0].legend(fontsize=6)

    axes[1].axhline(1.0, linestyle="-", color="#888888", linewidth=1.0)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("library records (log)")
    axes[1].set_ylabel("broadcast / join  (<1 means join is faster)")
    axes[1].set_title("E10 crossover: broadcast loses at P=32", fontsize=9)
    axes[1].legend(fontsize=6)

    target = out / "fig_e10_rerank.png"
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
    return [target]


def fig_e02_pareto(results: Path, out: Path) -> list[Path]:
    inputs = gather("e02_probe_grid_*.csv", results)
    if not inputs:
        return []
    fig, axes = plt.subplots(1, len(inputs), squeeze=False, figsize=(5.4 * len(inputs), 3.7))
    for ax, path in zip(axes[0], reversed(inputs)):
        rows = read_rows(path)
        for m in ("0", "1", "2"):
            points = [(float(r["cand_rate"])*100, float(r["recall"])*100)
                      for r in rows if r["m"] == m]
            ax.scatter(*zip(*points), s=22, label=f"m={m}")
        frontier = sorted((100*float(r["cand_rate"]),100*float(r["recall"]))
                          for r in rows if r["pareto"] == "1")
        ax.plot(*zip(*frontier), color="#2c435b", lw=1.2, label="Pareto frontier")
        ax.axhline(95, color="gray", ls=":", lw=.9)
        ax.axvline(5, color="gray", ls=":", lw=.9)
        ax.set(xscale="log", xlabel="Candidate rate, % (log scale)", ylabel="Labelled positive recall, %",
               title=f"{path.stem.split('_')[-1].upper()} | {len(rows)} settings")
        ax.legend(fontsize=8, loc="lower right", frameon=False)
    target = out / "fig_e02_pareto.png"
    fig.tight_layout()
    fig.savefig(target, dpi=160)
    plt.close(fig)
    return [target]


def fig_e06(results: Path, out: Path) -> list[Path]:
    paths = []
    for path in gather("e06_comparison_*.csv", results):
        rows = read_rows(path)
        fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 3.8))
        for r in (2, 4, 8):
            group = [v for v in rows if int(v["r"]) == r and v["algo"] == "minhash"]
            x = [int(v["hashes"]) for v in group]
            left.plot(x, [float(v["mse"]) for v in group], label=f"r={r}", marker="o", ms=4)
        left.plot(x, [float(v["theory_mse"]) for v in group], color="#283849", ls="--", label="Mean J(1-J)/k")
        left.set(xticks=x, xlabel="MinHash signature length k", ylabel="Mean squared error",
                 title="Estimator error on labelled and random pairs")
        for algo in ("simhash", "minhash"):
            group = [v for v in rows if v["algo"] == algo]
            for metric, marker in [("cosine","o"), ("jaccard","x")]:
                right.scatter([float(v["cand_rate"])*100 for v in group],
                              [float(v["recall_"+metric])*100 for v in group],
                              marker=marker, label=f"{algo} / {metric}", s=28)
        right.set(xscale="log", xlabel="Candidate rate, % (log scale)", ylabel="Top-100 recall, %",
                  title="Candidate cost and reference metric")
        for ax in (left, right):
            ax.legend(fontsize=8, frameon=False)
            ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        target = out / f"fig_e06_comparison_{path.stem.split('_')[-1]}.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        paths.append(target)
    return paths


def fig_e09(results: Path, out: Path) -> list[Path]:
    paths = []
    for path in gather("e09_stability_*.csv",results):
        rows = read_rows(path)
        fig, axes = plt.subplots(1,3,figsize=(11,3.4))
        for ax, field, name in zip(axes, ["map","recall","cand_rate"],
                                   ["Retrieval mAP","Labelled positive recall","Candidate rate"]):
            for m in sorted({r["m"] for r in rows}):
                subset = sorted((r for r in rows if r["m"] == m),key=lambda r:int(r["seed_base"]))
                offset = [int(r["seed_base"])-int(subset[0]["seed_base"]) for r in subset]
                ax.plot(offset, [float(r[field]) for r in subset], marker="o", label=f"m={m}")
            ax.set(xticks=offset, xlabel="Seed offset", title=name)
            ax.grid(axis="y", alpha=.2)
        axes[0].legend(fontsize=8,frameon=False)
        fig.tight_layout()
        target = out / f"fig_e09_stability_{path.stem.split('_')[-1]}.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        paths.append(target)
    return paths


def fig_baselines(results: Path, out: Path) -> list[Path]:
    paths = []
    for pattern, key, metric, title, xlabel in [
        ("e12_mapreduce_*.csv","engine","median_s","E12 | Build the same posting lists","Median time (seconds)"),
        ("e13_mllib_*.csv","algo","recall","E13 | MLlib vs exact top 100 (MINI)","Top-100 recall (%)")]:
        for path in gather(pattern,results):
            rows = read_rows(path)
            fig, ax = plt.subplots(figsize=(7,2.4))
            values = [float(r[metric]) * (100 if metric == "recall" else 1) for r in rows]
            bars = ax.barh([r[key] for r in rows], values, height=.52, color=["#22518d","#228276"])
            ax.bar_label(bars, fmt="%.2f", padding=5)
            ax.set(title=title,xlabel=xlabel,xlim=(0,max(values)*1.16))
            fig.tight_layout()
            target = out / f"fig_{path.stem}.png"
            fig.savefig(target,dpi=160)
            plt.close(fig)
            paths.append(target)
    return paths


BUILDERS = (fig_e02_pareto, fig_e06, fig_e09, fig_baselines, fig_e10, fig_e1, fig_e1b, fig_white, fig_s_curve, fig_e03, fig_e07, fig_skew, fig_e11, fig_e05, fig_e04)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="从 results/*.csv 生成全部图表（C-7）")
    parser.add_argument("--results", type=Path, default=Path.home() / "results")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"=== 从 {args.results} 生成图表到 {args.out} ===")
    written: list[Path] = []
    for builder in BUILDERS:
        written.extend(builder(args.results, args.out))
    print(f"=== 共生成 {len(written)} 张图 ===")
    for path in written:
        print(f"  {path}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
