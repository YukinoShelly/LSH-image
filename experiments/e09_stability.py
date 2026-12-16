"""E9: stability of the SimHash pipeline across five random-projection seeds.

Handbook 9.2 asks for "随机投影矩阵与哈希种子各取 5 个，报告均值 ± 标准差", and
E9 is the Should experiment that produces it.  The question it answers is *not*
"is the mean close to the theory" (that is E2) but **"how much does the answer
move when the hyperplanes are redrawn?"** -- a number the report needs before it
quotes a single-seed mAP.

What varies and what does not
-----------------------------
* ``config.seed`` (the *base* seed) has ``0..4`` added to it, so the five values
  are ``config.seed + 0..4`` -- with the project's ``config.seed = 20240601``
  that is ``20240601..20240605``, which puts the seed E2/E3 quoted **inside** the
  sample instead of beside it (an earlier draft used absolute seeds 0..4 and the
  first row's recall 0.9699 then contradicted E2's 0.9553, because
  ``derive_seed(0, "simhash", 128, 10)`` is not the geometry the report used).
  Handbook 16.3 requires the geometry seed to be derived from
  ``(base seed, 家族名, 参数)``, so the script calls
  :func:`pipeline.build_index.params_from_config` with the base seed replaced --
  it never invents a seed directly.  The reported ``seed_geometry`` column is the
  derived value, so a reader can recompute the hyperplanes from it.
* Everything else stays fixed: the same library, the same 500 queries, the same
  ``(b, r, m)``, the same white features, the same evaluation set.
* The **theoretical** R̂ / Ĉ are closed-form expectations over the cosine
  distributions, so they do **not** depend on the seed at all.  Their columns are
  therefore identical across the five rows and serve as the reference line --
  which is exactly what makes the measured scatter interpretable: if the scatter
  stays inside the E2 error budget, redrawing the hyperplanes changes nothing a
  report would notice.

Three things are measured per (config, seed), all from one Spark run:

1. **candidate-layer recall** (fraction of a query's positives that survive the
   banding) -- the quantity comparable to ``R̂``;
2. **candidate rate** -- comparable to ``Ĉ``;
3. **mAP** of the reranked Top-100 plus positives-recall@100 -- comparable to E3,
   i.e. what the report actually quotes.

The candidate layer reuses :func:`experiments.e02_measured.measure_config`'s
collection helper and the mAP path reuses ``pipeline.query_batch`` with the *same*
index object, so a seed's three numbers describe one index, not three runs.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import tempfile
import time

import numpy as np

from common.config import load_config
from eval.metrics import average_precision
from eval.spark_metrics import StageRecorder, write_unified_csv
from experiments.e02_measured import _collect_candidates, load_positives
from experiments.e02_simhash_params import load_ground_truth
from pipeline.build_index import params_from_config
from pipeline.query_batch import (
    build_query_rdd,
    candidate_pairs,
    load_query_ids,
    query_batch,
    query_key_rdd,
)

__all__ = [
    "DEFAULT_CONFIGS",
    "DEFAULT_SEED_OFFSETS",
    "DEFAULT_TOPK",
    "DESCRIPTION",
    "E09_FIELDS",
    "default_seeds",
    "geometry_seed",
    "parse_configs",
    "summarise_seeds",
]

DESCRIPTION = "E9 稳定性：5 组随机投影种子下召回、候选率与 mAP 的均值 ± 标准差"

#: Offsets applied to ``config.seed``.  The offsets (not absolute seeds) are the
#: default because the project's own numbers were produced with
#: ``config.seed = 20240601``: with offset 0 inside the set, the seed E2/E3
#: quoted is one of the five samples instead of an unrelated geometry, and the
#: first row can be checked against ``metrics_e03.csv`` and
#: ``e02_measured_s.csv`` directly.
DEFAULT_SEED_OFFSETS = (0, 1, 2, 3, 4)


def default_seeds(config) -> list[int]:
    """The five base seeds: ``config.seed + 0..4``."""
    return [int(config.seed) + offset for offset in DEFAULT_SEED_OFFSETS]

#: The three operating points that matter for the report: the E3 miss, the
#: recommendation, and the alternative geometry from E2's feasible set.
DEFAULT_CONFIGS = ((128, 10, 0), (128, 10, 1), (128, 8, 0))

DEFAULT_TOPK = 100

E09_FIELDS = [
    "exp", "tier", "algo", "b", "r", "m", "k_sig",
    "seed_base", "seed_geometry", "queries", "positives",
    "R_hat", "C_hat", "recall", "recall_err", "cand_rate", "cand_rate_err",
    "mean_candidates", "map", "pos_recall_at_100", "topk",
    "elapsed_s", "shuffle_read_bytes", "shuffle_write_bytes", "notes",
]

SUMMARY_FIELDS = ("recall", "cand_rate", "map", "pos_recall_at_100", "elapsed_s")


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def parse_configs(text: str) -> list[tuple[int, int, int]]:
    """``"128x10+m0,128x10+m1"`` -> ``[(128, 10, 0), (128, 10, 0), ...]``.

    A compact command-line form so a sweep can be trimmed without editing the
    script; the default list is what the report quotes.
    """
    configs: list[tuple[int, int, int]] = []
    for chunk in str(text).replace(";", ",").split(","):
        token = chunk.strip().lower()
        if not token:
            continue
        if "x" not in token or "+m" not in token:
            raise ValueError(f"配置 {chunk!r} 应形如 128x10+m0")
        bands, _, rest = token.partition("x")
        rows, _, probes = rest.partition("+m")
        try:
            configs.append((int(bands), int(rows), int(probes)))
        except ValueError:
            raise ValueError(f"配置 {chunk!r} 里的数字无法解析") from None
    if not configs:
        raise ValueError("至少需要一个配置")
    return configs


def geometry_seed(config, bands: int, rows: int, base_seed: int) -> int:
    """The SimHash geometry seed a base seed produces (contract 16.3).

    ``params_from_config`` derives it as ``derive_seed(config.seed, "simhash",
    bands, rows)``, so replacing the base seed is enough to redraw the
    hyperplanes.  Deriving through the contract function (instead of calling the
    random generator with a hand-picked seed) is what keeps E9's settings
    reproducible by B and C.
    """
    seeded = replace(config, seed=int(base_seed))
    return int(params_from_config(seeded, "simhash", bands=int(bands), rows=int(rows)).seed)


def summarise_seeds(rows, fields=SUMMARY_FIELDS) -> dict:
    """Per ``(b, r, m)`` mean / std / min / max over the seeds.

    Population std (``statistics.pstdev``) on purpose: the five seeds *are* the
    whole set being reported, not a sample of a larger population, and with n=5
    the sample std would flatter the spread by 12%.
    """
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (int(row["b"]), int(row["r"]), int(row["m"]))
        grouped.setdefault(key, []).append(row)

    summary: dict = {}
    for (bands, band_rows, probes), group in sorted(grouped.items()):
        entry: dict = {"seeds": len(group)}
        for field in fields:
            values = [float(row[field]) for row in group if row.get(field) not in (None, "")]
            if not values:
                continue
            entry[field] = {
                "mean": round(statistics.fmean(values), 6),
                "std": round(statistics.pstdev(values), 6) if len(values) > 1 else 0.0,
                "min": round(min(values), 6),
                "max": round(max(values), 6),
                "n": len(values),
            }
        # What the report needs to say out loud: does the seed change the answer
        # by more than the decision threshold (mAP loss budget 0.01)?
        if "map" in entry:
            entry["map_spread"] = round(entry["map"]["max"] - entry["map"]["min"], 6)
        summary[f"{bands}x{band_rows}+m{probes}"] = entry
    return summary


def library_size(config, tier: str) -> int:
    """Number of images in the tier, from ``data/tiers/<tier>.txt`` (C-2).

    The tier id file is the authoritative list (C-2 writes it), so the candidate
    rate denominator comes from the same place the query set does.  Falls back to
    the id file from ``config.tier_id_file`` only; a missing file is an error
    rather than a silent zero (a zero denominator would make every rate infinite).
    """
    path = config.tier_id_file(tier)
    if not path.is_file():
        raise SystemExit(f"缺少档位 id 文件 {path}（先跑 data_prep.pack_parquet）")
    lines = [line for line in path.read_text(encoding="utf-8").split() if line.strip()]
    if not lines:
        raise SystemExit(f"{path} 是空的")
    return len(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="基种子列表，默认 config.seed + 0..4")
    parser.add_argument("--configs", default=",".join(
        f"{b}x{r}+m{m}" for b, r, m in DEFAULT_CONFIGS))
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--partitions", type=int, default=None)
    parser.add_argument("--gt", type=Path, default=None,
                        help="gt_topk_s.npz（R̂/Ĉ 的余弦样本）")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# One (seed, config) measurement
# ---------------------------------------------------------------------------


def measure_one(context, config, tier, params, probes, positives, query_ids,
                n_db, topk, scratch_root) -> dict:
    """Candidate-layer recall/rate plus reranked mAP, from one index."""
    from pipeline.build_index import build_index

    started = time.monotonic()
    index_result = build_index(
        context, config, tier, params=params, with_stats=False,
    )
    index = index_result.index

    # (1) candidate layer -- the quantity comparable to R_hat
    queries = build_query_rdd(context, config, tier, query_ids, algo=params.algo).cache()
    try:
        keys = query_key_rdd(queries, params, probes)
        candidates = candidate_pairs(index, keys, index.getNumPartitions()).cache()
        collected = _collect_candidates(candidates)
        candidates.unpersist()
    finally:
        queries.unpersist()

    recalls, rates, counts = [], [], []
    for qid in query_ids:
        found = set(collected.get(int(qid), ()))
        expected = positives.get(int(qid), set())
        counts.append(len(found))
        if expected:
            recalls.append(len(found & expected) / len(expected))
        rates.append(len(found) / float(n_db))

    # (2) reranked Top-k -- what the report quotes as mAP
    scratch = replace(config, paths={**config.paths, "results_root": scratch_root})
    ranked = query_batch(
        context, scratch, params.algo, tier, index_result=index_result, params=params,
        probe_count=probes, topk=topk, rerank="broadcast", query_ids=query_ids,
    )
    index.unpersist()

    ap_scores, topk_hits = [], []
    for row in ranked.rows:
        expected = positives.get(int(row["qid"])) or set()
        if not expected:
            continue
        ap_scores.append(average_precision(row["topk_ids"], expected))
        top = set(int(value) for value in row["topk_ids"])
        topk_hits.append(len(top & expected) / float(len(expected)))

    return {
        "recall": round(float(np.mean(recalls)), 6) if recalls else None,
        "cand_rate": round(float(np.mean(rates)), 6) if rates else None,
        "mean_candidates": round(float(np.mean(counts)), 2) if counts else None,
        "map": round(float(np.mean(ap_scores)), 6) if ap_scores else None,
        "pos_recall_at_100": round(float(np.mean(topk_hits)), 6) if topk_hits else None,
        "elapsed_s": round(time.monotonic() - started, 1),
    }


def main(argv=None) -> int:
    from common.spark_session import create_context

    args = parse_args(argv)
    config = load_config()
    if args.seeds is None:
        args.seeds = default_seeds(config)
    tier = (args.tier or config.tier).upper()
    out = Path(args.out) if args.out is not None else config.results_root
    configs = parse_configs(args.configs)
    gt_path = Path(args.gt) if args.gt is not None else config.results_root / f"gt_topk_{tier.lower()}.npz"
    if not gt_path.is_file():
        raise SystemExit(f"缺少 {gt_path}（R̂/Ĉ 的余弦样本）")
    pos_cos, all_cos = load_ground_truth(gt_path)
    gt_json = config.results_root / "gt_holidays.json"
    positives = load_positives(gt_json)

    print(f"=== E9 稳定性：{len(args.seeds)} 个基种子 × {len(configs)} 组配置 "
          f"（k={args.topk}, tier={tier}）===")
    print(f"  F_pos {pos_cos.size} 个样本（均值 {pos_cos.mean():.4f}）、"
          f"F_all {all_cos.size} 个样本（均值 {all_cos.mean():+.4f}）")

    scratch = Path(tempfile.mkdtemp(prefix="e09-"))
    rows: list[dict] = []
    query_ids = load_query_ids(config, tier)
    n_db = library_size(config, tier)
    print(f"  查询 {len(query_ids)} 个，图库 {n_db:,} 张")

    from lsh.params import predict_cand_rate, predict_recall

    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"e09-stability-{tier}")
    try:
        for base_seed in args.seeds:
            for bands, band_rows, probes in configs:
                seeded = replace(config, seed=int(base_seed))
                params = params_from_config(seeded, "simhash", bands=bands, rows=band_rows)
                recorder = StageRecorder(context)
                recorder.start()
                measured = measure_one(context, seeded, tier, params, probes, positives,
                                       query_ids, n_db, args.topk, scratch)
                cost = recorder.finish()

                # Closed-form R̂/Ĉ exist for the plain banding model only; with
                # m >= 1 the script reports what it measured and leaves them blank
                # rather than pretending formula A.3 covers multiprobe.
                r_hat = predict_recall(pos_cos, bands, band_rows) if probes == 0 else None
                c_hat = predict_cand_rate(all_cos, bands, band_rows) if probes == 0 else None
                recall_err = (abs(r_hat - measured["recall"])
                              if r_hat is not None and measured["recall"] is not None else None)
                rate_err = (abs(c_hat - measured["cand_rate"])
                            if c_hat is not None and measured["cand_rate"] is not None else None)

                notes = (f"n_db={n_db}; seed_rule=derive_seed(base, simhash, b, r); "
                         f"cost_source={cost['source']}")
                if probes > 0:
                    notes += "; m>0 无闭式理论（R_hat/C_hat 留空）"
                rows.append({
                    "exp": "e09",
                    "tier": tier,
                    "algo": "simhash",
                    "b": bands,
                    "r": band_rows,
                    "m": probes,
                    "k_sig": bands * band_rows,
                    "seed_base": int(base_seed),
                    "seed_geometry": int(params.seed),
                    "queries": len(query_ids),
                    "positives": int(sum(len(positives.get(int(q), ())) for q in query_ids)),
                    "R_hat": None if r_hat is None else round(r_hat, 6),
                    "C_hat": None if c_hat is None else round(c_hat, 6),
                    "recall": measured["recall"],
                    "recall_err": None if recall_err is None else round(recall_err, 6),
                    "cand_rate": measured["cand_rate"],
                    "cand_rate_err": None if rate_err is None else round(rate_err, 6),
                    "mean_candidates": measured["mean_candidates"],
                    "map": measured["map"],
                    "pos_recall_at_100": measured["pos_recall_at_100"],
                    "topk": args.topk,
                    "elapsed_s": measured["elapsed_s"],
                    "shuffle_read_bytes": cost["shuffle_read_bytes"],
                    "shuffle_write_bytes": cost["shuffle_write_bytes"],
                    "notes": notes,
                })
                print(f"  seed={base_seed} (geom …{params.seed & 0xffff:04x}) "
                      f"{bands}x{band_rows}+m{probes}: recall={rows[-1]['recall']} "
                      f"cand={rows[-1]['cand_rate']} mAP={rows[-1]['map']} "
                      f"{rows[-1]['elapsed_s']}s", flush=True)
    finally:
        context.stop()

    csv_path = out / f"e09_stability_{tier.lower()}.csv"
    write_unified_csv(csv_path, rows, key=("exp", "b", "r", "m", "seed_base"),
                      fieldnames=E09_FIELDS)
    summary = summarise_seeds(rows)
    report_path = out / f"e09_stability_{tier.lower()}_report.json"
    report_path.write_text(json.dumps({
        "tier": tier, "seeds": [int(value) for value in args.seeds],
        "configs": [f"{b}x{r}+m{m}" for b, r, m in configs],
        "topk": args.topk, "summary": summary,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print()
    print(f"=== 已写入 {csv_path}（{len(rows)} 行）与 {report_path.name} ===")
    print(f"  {'配置':<12} {'指标':<17} {'均值':>9} {'标准差':>9} {'最小':>9} {'最大':>9}")
    for name, entry in summary.items():
        for field in SUMMARY_FIELDS:
            stats = entry.get(field)
            if not stats:
                continue
            print(f"  {name:<12} {field:<17} {stats['mean']:>9.4f} {stats['std']:>9.4f} "
                  f"{stats['min']:>9.4f} {stats['max']:>9.4f}")
        if "map_spread" in entry:
            print(f"  {name:<12} {'mAP 极差':<17} {entry['map_spread']:>9.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
