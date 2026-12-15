"""Synthetic feature tiers for the scale curve -- task B-8 of handbook v3.0 section 14.

Contract of B-8:

    ==========  =====================================================================
    输出        按 5.3 节生成 XL 档 10⁶ 条，副本数 ≤ 5，仅供 E4
    ==========  =====================================================================

Handbook 5.3, verbatim::

    x' = normalize(x + sigma * eps),  eps ~ N(0, I),  sigma in [0.3, 0.5]
    生成到 10^6 条，每个原向量的副本数 <= 5，避免人造巨桶

The two constraints pull against each other
-------------------------------------------
"10^6 records" and "at most 5 copies per original" together need **at least
200,000 originals**.  The handbook builds the synthetic tier from the M or L tier
(60k / 180k real images) and even L only reaches 900k at five copies each, so
10^6 is a round target rather than an exactly attainable one.

This project has the S tier: 32,098 originals, hence 160,490 records at five
copies each.  That is what this generator produces, and the shortfall is
**reported rather than hidden**.  Quietly raising the copy count to reach 10^6
would cause exactly the failure the constraint exists to prevent: 31 copies of
one image all land in the same bands, the bucket-size distribution stops being
the real one, and E4 would be measuring an artefact of the generator instead of
how the pipeline scales.

The same command scales with no code change once more originals exist:

    32,098 originals (S)  -> 160,490 records
    57,098 originals (M)  -> 285,490 records
   175,098 originals (L)  -> 875,490 records

What the tiers are for, and what they are not
---------------------------------------------
XL is for **cost only**.  Nothing here is an image, so there is no ground truth
and no accuracy can be measured on it -- E4 reports runtime and shuffle bytes
against scale, and every table that quotes XL has to say so.  The records are
kept out of ``metrics_*.csv`` for the same reason.

Ids
---
Handbook 5.2.5 reserves ``id = prefix * 10^7 + sequence`` for datasets
(Holidays=1, Copydays=2, Caltech=3, MIRFLICKR=4, COCO=5) but says nothing about
synthetic rows.  This module uses **prefix 9**, which cannot collide with any
real id range, so a record's origin is readable from its id alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import time

import numpy as np

from common.config import Config, derive_seed, load_config

__all__ = [
    "DEFAULT_COPIES",
    "DEFAULT_TARGET",
    "DESCRIPTION",
    "SIGMA_RANGE",
    "SYNTH_ID_PREFIX",
    "SynthPlan",
    "perturbed_copies",
    "plan",
    "synthesise",
    "synthesise_rdd",
    "write_synth",
]

DESCRIPTION = "合成特征（契约 B-8）：按手册 5.3 生成 XL 档，副本数 ≤ 5"

#: Handbook 5.3: "每个原向量的副本数 <= 5，避免人造巨桶".
DEFAULT_COPIES = 5
#: Handbook 5.3: "生成到 10^6 条".
DEFAULT_TARGET = 1_000_000
#: Handbook 5.3: sigma in [0.3, 0.5].
SIGMA_RANGE = (0.3, 0.5)
#: Handbook 5.2.5 gives prefixes 1..5 to the real datasets; 9 is free.
SYNTH_ID_PREFIX = 9 * 10**7

SCHEMA = [("id", "int64"), ("vec", "list<float32>")]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SynthPlan:
    """How many records the constraints allow, and how they divide up."""

    originals: int
    target: int
    copies: int
    records: int
    base: int
    remainder: int
    capped: bool

    @property
    def shortfall(self) -> int:
        return max(self.target - self.records, 0)

    @property
    def originals_needed(self) -> int:
        """Originals required to reach ``target`` at ``copies`` each."""
        return -(-self.target // self.copies)

    def describe(self) -> dict:
        return {
            "originals": self.originals,
            "target": self.target,
            "copies": self.copies,
            "records": self.records,
            "copies_per_original_base": self.base,
            "originals_with_one_more": self.remainder,
            "capped_by_copy_limit": self.capped,
            "shortfall": self.shortfall,
            "originals_needed_for_target": self.originals_needed,
        }


def plan(originals: int, target: int = DEFAULT_TARGET,
         copies: int = DEFAULT_COPIES) -> SynthPlan:
    """Decide how many synthetic records to generate.

    ``records = min(target, originals * copies)`` -- the copy limit wins whenever
    it is the binding constraint, which is the whole point of having it.  Copies
    are then spread as evenly as possible: every original gets ``base`` copies and
    the first ``remainder`` originals get one more, so the maximum is still
    ``<= copies`` and no original is favoured.
    """
    if originals <= 0:
        raise ValueError("need at least one original vector")
    if copies < 1:
        raise ValueError(f"copies={copies} would generate nothing")
    if target < 0:
        raise ValueError("target cannot be negative")

    ceiling = originals * copies
    records = min(target, ceiling)
    base, remainder = divmod(records, originals)
    return SynthPlan(
        originals=originals, target=target, copies=copies, records=int(records),
        base=int(base), remainder=int(remainder), capped=records < target,
    )


# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------


def perturbed_copies(vector, image_id: int, count: int,
                     sigma_range=SIGMA_RANGE, seed: int = 0):
    """Yield ``count`` perturbed, re-normalised copies of one vector.

    The RNG is seeded from ``(seed, image_id)`` rather than from the partition
    index, so an original's copies are identical no matter how the source happens
    to be partitioned -- which is what lets the Spark path and the NumPy path be
    compared for equality, and what makes the tier reproducible.
    """
    from numpy.random import PCG64, Generator

    if count <= 0:
        return
    generator = Generator(PCG64([int(seed) & 0xFFFFFFFF, int(image_id) & 0xFFFFFFFF]))
    base = np.asarray(vector, dtype=np.float64)
    for _ in range(count):
        sigma = float(generator.uniform(*sigma_range))
        noise = generator.standard_normal(base.shape)
        perturbed = base + sigma * noise
        norm = float(np.linalg.norm(perturbed))
        if norm > 0:
            perturbed = perturbed / norm
        yield perturbed.astype(np.float32)


def copy_count(position: int, plan: SynthPlan) -> int:
    """Copies for the original at ``position`` (0-based, in source order)."""
    return plan.base + (1 if position < plan.remainder else 0)


def synthesise(ids, matrix, plan: SynthPlan, *, sigma_range=SIGMA_RANGE,
               seed: int = 0, id_prefix: int = SYNTH_ID_PREFIX):
    """NumPy reference: ``(ids, matrix) -> (new_ids, new_matrix)``.

    Kept alongside :func:`synthesise_rdd` so the distributed path can be checked
    for exact equality, in the same way B-3 checks its signatures.
    """
    out_ids: list[int] = []
    out_rows: list[np.ndarray] = []
    for position, (image_id, vector) in enumerate(zip(ids, matrix)):
        count = copy_count(position, plan)
        base_id = id_prefix + position * plan.copies
        for offset, copy in enumerate(
            perturbed_copies(vector, int(image_id), count, sigma_range, seed)
        ):
            out_ids.append(base_id + offset)
            out_rows.append(copy)
    if not out_rows:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    return np.asarray(out_ids, dtype=np.int64), np.stack(out_rows)


def synthesise_rdd(source, plan: SynthPlan, *, sigma_range=SIGMA_RANGE,
                   seed: int = 0, id_prefix: int = SYNTH_ID_PREFIX):
    """Distributed path: ``RDD[(id, vec)] -> RDD[(synth_id, vec)]``.

    ``zipWithIndex`` fixes the position that decides which originals get the extra
    copy; it is a shuffle, but the plan cannot be honoured without a global
    ordering and it costs one pass over the originals only, not over the copies.
    """
    indexed = source.zipWithIndex()

    def emit(items):
        for (image_id, vector), position in items:
            count = copy_count(int(position), plan)
            base_id = id_prefix + int(position) * plan.copies
            for offset, copy in enumerate(
                perturbed_copies(vector, int(image_id), count, sigma_range, seed)
            ):
                yield int(base_id + offset), copy

    return indexed.mapPartitions(emit)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_synth(rdd, path, batch_size: int = 50_000) -> Path:
    """Write ``(id, vec)`` Parquet in batches, schema identical to contract 16.2.

    Batched through ``toLocalIterator`` so the driver never holds the whole tier:
    10^6 x 256 float32 is 1 GB, which would be uncomfortable even on this VM.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("id", pa.int64()), ("vec", pa.list_(pa.float32()))])

    writer = pq.ParquetWriter(path, schema, compression="zstd")
    buffer: list[tuple[int, list[float]]] = []
    written = 0
    try:
        for image_id, vector in rdd.toLocalIterator():
            buffer.append((int(image_id), np.asarray(vector, dtype=np.float32).tolist()))
            if len(buffer) >= batch_size:
                written += _flush(writer, schema, buffer)
                buffer.clear()
        if buffer:
            written += _flush(writer, schema, buffer)
    finally:
        writer.close()
    return path


def _flush(writer, schema, buffer) -> int:
    import pyarrow as pa

    table = pa.Table.from_pylist(
        [{"id": image_id, "vec": vector} for image_id, vector in buffer],
        schema=schema,
    )
    writer.write_table(table)
    return len(buffer)


def write_report(path, plan_obj: SynthPlan, extra: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "task": "B-8",
        "tier": extra.get("name"),
        "source_tier": extra.get("source_tier"),
        "source_features": str(extra.get("source_features", "")),
        "sigma_range": list(extra.get("sigma_range", SIGMA_RANGE)),
        "seed": extra.get("seed"),
        "id_prefix": extra.get("id_prefix", SYNTH_ID_PREFIX),
        "elapsed_s": round(float(extra.get("elapsed_s", 0.0)), 1),
        "note": "XL 档只用于运行成本随规模变化的曲线，不参与准确率评估",
        **plan_obj.describe(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--tier", default=None, help="源档位，默认取 config.yaml")
    parser.add_argument("--features", type=Path, default=None,
                        help="源白化特征，默认取 features_dir/white_<model>_<tier>.parquet")
    parser.add_argument("--name", default="xl", help="输出名：synth_<name>.parquet")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--copies", type=int, default=DEFAULT_COPIES,
                        help="每个原向量的副本上限（手册 5.3 规定 ≤5）")
    parser.add_argument("--sigma-min", type=float, default=SIGMA_RANGE[0])
    parser.add_argument("--sigma-max", type=float, default=SIGMA_RANGE[1])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--master", default=None)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    from common.spark_session import create_context
    from pipeline.build_index import read_feature_rdd

    args = parse_args(argv)
    config = load_config()
    tier = (args.tier or config.tier).upper()
    model = str(config.feature.get("model", "dinov2"))
    features = Path(args.features) if args.features is not None else (
        config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    )
    if not features.is_file():
        raise SystemExit(f"缺少白化特征 {features}")
    out_dir = Path(args.out) if args.out is not None else config.features_dir
    seed = int(args.seed) if args.seed is not None else derive_seed(
        config, "synth", args.target, args.copies
    )
    sigma_range = (args.sigma_min, args.sigma_max)
    if not 0 <= sigma_range[0] <= sigma_range[1]:
        raise SystemExit(f"sigma 区间不合法：{sigma_range}")
    if args.copies > DEFAULT_COPIES:
        print(f"  ! 手册 5.3 规定副本数 ≤ {DEFAULT_COPIES}，本次指定了 {args.copies}，"
              f"桶分布将不再代表真实数据", flush=True)

    print(f"=== B-8 合成特征：源 {tier}（{features.name}），目标 {args.target:,} 条 ===")
    started = time.time()
    context = create_context(config, local=args.local, master=args.master,
                             app_name=f"synth-{args.name}")
    try:
        source = read_feature_rdd(context, features).cache()
        originals = int(source.count())
        plan_obj = plan(originals, args.target, args.copies)
        print(f"  原向量 {originals:,} 个 × 最多 {args.copies} 副本 → "
              f"实际生成 {plan_obj.records:,} 条")
        if plan_obj.capped:
            print(f"  ! 未达到目标：差 {plan_obj.shortfall:,} 条。要让 {args.target:,} 条"
                  f"且每原向量 ≤{args.copies} 副本，需要 {plan_obj.originals_needed:,} 个"
                  f"原向量，当前只有 {originals:,} 个。", flush=True)
            print(f"    补齐档位后同一条命令即可：M 档（+MIRFLICKR 25k）= "
                  f"{(originals + 25_000) * args.copies:,} 条，L 档（+COCO 118k）= "
                  f"{(originals + 143_000) * args.copies:,} 条 ≈ 手册的 10⁶。", flush=True)

        copies = synthesise_rdd(source, plan_obj, sigma_range=sigma_range, seed=seed)
        target = out_dir / f"synth_{args.name}.parquet"
        write_synth(copies, target)
        source.unpersist()
    finally:
        context.stop()

    elapsed = time.time() - started
    report = write_report(
        config.results_root / f"synth_{args.name}_report.json", plan_obj,
        {"name": args.name, "source_tier": tier, "source_features": features,
         "sigma_range": sigma_range, "seed": seed, "elapsed_s": elapsed},
    )
    print(f"  {target}（{target.stat().st_size / 1048576:.1f} MB）")
    print(f"  {report}")
    print(f"  耗时 {elapsed:.1f} s")
    print("  注意：XL 档只用于运行成本随规模变化的曲线，不参与准确率评估。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
