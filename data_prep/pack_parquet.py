"""Pack the datasets into the Parquet layout of contract 16.1 (task C-2).

Deliverables, per handbook v3.0 C-2 and section 16.1:

======================  =======================================================
``<data>/parquet/<ds>/part-*.parquet``  one directory per dataset, 128-256 MB shards,
                                        columns ``id, src, group, is_query, attack, bytes``
``<data>/tiers/S.txt``                  global id list of the tier, one per line
``<data>/thumbnails/<id>.jpg``          small previews for the demo
``<data>/thumbnails_map.json``          ``str(id) -> relative thumbnail path``
``<results>/gt_holidays.json``          query id -> [positive ids]
``<results>/gt_copydays.json``          original id -> {variant id: attack type}
======================  =======================================================

The thumbnail map lives next to the thumbnails, not under ``results``: its values
are relative to the data root, so ``<data>/thumbnails_map.json`` is the only
location where ``Path(map_path).parent / value`` resolves (docs/路径约定.md §6).

Preprocessing rules from 5.2: EXIF transpose, short side scaled down to 256
(never up), JPEG re-encode, ``id = prefix * 10**7 + index`` so every image has one
global integer key, and interference images get ``group = -1``.

``attack`` is the Copydays attack type (``crop`` / ``jpeg`` / ``strong``) and is
empty for every other dataset -- the column always exists so that B and C read
one schema regardless of which datasets are mounted.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
import io
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

SHORT_SIDE = 256
THUMB_SIDE = 96
JPEG_QUALITY = 92
ROWS_PER_FILE = 8_000
ID_SCALE = 10_000_000
DATASET_PREFIX = {"holidays": 1, "caltech256": 2, "copydays": 3, "mirflickr": 4, "coco": 5}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
ATTACK_TOKENS = ("crop", "jpeg", "strong")

SCHEMA = pa.schema(
    [
        ("id", pa.int64()),
        ("src", pa.string()),
        ("group", pa.int32()),
        ("is_query", pa.bool_()),
        ("attack", pa.string()),
        ("bytes", pa.binary()),
    ]
)


@dataclass(frozen=True)
class Record:
    path: Path
    src: str
    group: int
    is_query: bool
    attack: str = ""


def _resize(image: Image.Image, short_side: int) -> Image.Image:
    width, height = image.size
    scale = short_side / min(width, height)
    if scale >= 1.0:
        return image
    return image.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))), Image.LANCZOS
    )


def _encode(path: Path, short_side: int, thumb_side: int) -> tuple[bytes, bytes]:
    """Decode, orient, scale and re-encode; returns ``(packed bytes, thumbnail bytes)``."""
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        packed = _resize(oriented, short_side)
        buffer = io.BytesIO()
        packed.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        thumb_buffer = io.BytesIO()
        _resize(oriented, thumb_side).save(thumb_buffer, format="JPEG", quality=80)
    return buffer.getvalue(), thumb_buffer.getvalue()


def _attack_of(path: Path) -> str:
    text = str(path.with_suffix("")).lower()
    for token in ATTACK_TOKENS:
        if token in text:
            return token
    return ""


def holidays_records(directory: Path) -> tuple[list[Record], dict]:
    """Ground truth from ``groundtruth.json``; leftovers fall back to the filename."""
    images_dir = directory / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"missing Holidays images directory: {images_dir}")
    truth_path = directory / "groundtruth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.is_file() else {}

    labelled: dict[str, tuple[int, bool]] = {}
    for key in sorted(truth, key=lambda item: int(item)):
        entry = truth[key]
        group = int(key)
        labelled.setdefault(entry["query"], (group, True))
        for name in entry["similar"]:
            labelled.setdefault(name, (group, False))

    records: list[Record] = []
    uncovered: list[str] = []
    for path in sorted(images_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.name in labelled:
            group, is_query = labelled[path.name]
        else:
            stem = path.stem
            if len(stem) < 6 or not stem[:4].isdigit():
                raise SystemExit(f"cannot derive a group from Holidays name: {path.name}")
            group, is_query = int(stem[:4]), stem[4:6] == "00"
            uncovered.append(path.name)
        records.append(Record(path, "holidays", group, is_query))

    stats = {
        "ground_truth_groups": len(truth),
        "images": len(records),
        "queries": sum(1 for record in records if record.is_query),
        "positives": sum(1 for record in records if not record.is_query),
        "uncovered_images": len(uncovered),
        "uncovered_sample": uncovered[:10],
    }
    return records, stats


def caltech_records(directory: Path) -> tuple[list[Record], dict]:
    """Every Caltech-256 image is interference: ``group = -1``, no attack."""
    roots = sorted(path for path in directory.iterdir() if path.is_dir())
    if not roots:
        raise SystemExit(f"no category directories under {directory}")
    chosen = next((root for root in roots if root.name == "256_ObjectCategories"), roots[0])
    ignored = [root.name for root in roots if root != chosen]
    if ignored:
        print(f"  ! 多个顶层目录，使用 {chosen.name}，忽略 {ignored}")
    records = [
        Record(path, "caltech256", -1, False)
        for path in sorted(chosen.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    categories = {record.path.parent.name for record in records}
    stats = {
        "images": len(records),
        "categories": len(categories),
        "background_class": sum(1 for name in categories if "clutter" in name),
    }
    return records, stats


def copydays_records(directory: Path | None) -> tuple[list[Record], dict]:
    """Optional: Copydays originals plus their crop/jpeg/strong variants.

    Every variant shares the group of its original, so the positive set of an
    original is exactly its attacked copies. ``attack`` is inferred from the
    path (``crop`` / ``jpeg`` / ``strong``), which is how the mirrors lay them
    out. The official strong set uses 200001, 200002, ... for original 200000.
    """
    if directory is None or not Path(directory).is_dir():
        return [], {"available": False, "images": 0}
    directory = Path(directory)
    images = sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    originals = [p.stem for p in images if not _attack_of(p.relative_to(directory))]
    groups = {name: i for i, name in enumerate(originals)}
    if len(groups) != len(originals):
        raise ValueError("Copydays 原图名称重复")
    records: list[Record] = []
    for path in images:
        attack = _attack_of(path.relative_to(directory))
        stem = path.stem
        if attack and stem not in groups and stem.isdigit() and len(stem) == 6:
            stem = stem[:4] + "00"
        if stem not in groups:
            raise ValueError(f"Copydays 变体找不到对应原图 {path.name}")
        records.append(
            Record(path, "copydays", groups[stem], is_query=(attack == ""), attack=attack)
        )
    stats = {
        "available": True,
        "images": len(records),
        "originals": sum(1 for record in records if record.attack == ""),
        "variants": sum(1 for record in records if record.attack),
    }
    return records, stats


def assign_ids(records: list[Record]) -> list[tuple[int, Record]]:
    """Global ids ``prefix * 10**7 + index``, one deterministic sequence per dataset."""
    counters: dict[str, int] = {}
    pairs: list[tuple[int, Record]] = []
    for record in sorted(records, key=lambda item: (item.src, item.path.parent.name, item.path.name)):
        index = counters.get(record.src, 0)
        counters[record.src] = index + 1
        pairs.append((DATASET_PREFIX[record.src] * ID_SCALE + index, record))
    return pairs


def pack_dataset(
    pairs: list[tuple[int, Record]],
    parquet_dir: Path,
    thumbnail_dir: Path,
    workers: int,
    short_side: int,
    thumb_side: int,
) -> tuple[list[dict], dict[int, str]]:
    """Write one dataset's shards plus its thumbnails; return shard stats and the map."""
    parquet_dir.mkdir(parents=True, exist_ok=True)
    thumbnail_dir.mkdir(parents=True, exist_ok=True)
    for stale in parquet_dir.glob("part-*.parquet"):
        stale.unlink()

    written: list[dict] = []
    thumbnail_map: dict[int, str] = {}
    rows: list[dict] = []
    started = time.time()

    def flush() -> None:
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        target = parquet_dir / f"part-{len(written):03d}.parquet"
        pq.write_table(table, target, compression="zstd")
        written.append(
            {
                "file": str(target),
                "rows": table.num_rows,
                "bytes": target.stat().st_size,
                "first_id": rows[0]["id"],
                "last_id": rows[-1]["id"],
            }
        )
        rows.clear()

    encode = partial(_encode, short_side=short_side, thumb_side=thumb_side)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, ((row_id, record), (packed, thumb)) in enumerate(
            zip(pairs, pool.map(encode, [record.path for _, record in pairs], chunksize=32)),
            start=1,
        ):
            thumb_path = thumbnail_dir / f"{row_id}.jpg"
            thumb_path.write_bytes(thumb)
            thumbnail_map[row_id] = str(thumb_path.relative_to(thumbnail_dir.parent))
            rows.append(
                {
                    "id": row_id,
                    "src": record.src,
                    "group": record.group,
                    "is_query": record.is_query,
                    "attack": record.attack,
                    "bytes": packed,
                }
            )
            if len(rows) >= ROWS_PER_FILE:
                flush()
            if done % 5_000 == 0:
                rate = done / max(time.time() - started, 1e-9)
                print(f"  ... {done}/{len(pairs)} 张（{rate:.0f} 张/秒）", flush=True)
    flush()
    return written, thumbnail_map


def write_ground_truth(
    results_dir: Path,
    holidays: list[Record],
    holiday_ids: dict[int, Record],
    copydays: list[Record],
    copydays_ids: dict[int, Record],
) -> dict:
    """Write ``gt_holidays.json`` / ``gt_copydays.json`` (contract C-2)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    by_group: dict[int, list[int]] = {}
    query_of_group: dict[int, int] = {}
    for image_id, record in holiday_ids.items():
        by_group.setdefault(record.group, []).append(image_id)
        if record.is_query:
            query_of_group[record.group] = image_id
    gt_holidays = {
        str(query_of_group[group]): sorted(image_id for image_id in members if image_id != query_of_group[group])
        for group, members in sorted(by_group.items())
        if group in query_of_group
    }
    (results_dir / "gt_holidays.json").write_text(
        json.dumps(gt_holidays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary = {"holidays": {"queries": len(gt_holidays),
                            "positives": sum(len(v) for v in gt_holidays.values())}}
    if copydays:
        original_of_group: dict[int, int] = {}
        variants: dict[str, dict[str, str]] = {}
        for image_id, record in copydays_ids.items():
            if record.attack == "":
                original_of_group[record.group] = image_id
            else:
                variants.setdefault(str(record.group), {})[str(image_id)] = record.attack
        gt_copydays = {
            str(original_of_group[int(group)]): mapping
            for group, mapping in sorted(variants.items())
            if int(group) in original_of_group
        }
        (results_dir / "gt_copydays.json").write_text(
            json.dumps(gt_copydays, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary["copydays"] = {
            "originals": len(gt_copydays),
            "variants": sum(len(v) for v in gt_copydays.values()),
        }
    return summary


def write_tier_manifest(tiers_dir: Path, tiers: dict[str, list[int]]) -> list[Path]:
    """Write ``data/tiers/<TIER>.txt``: one global id per line, sorted."""
    tiers_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for tier, ids in tiers.items():
        if not ids:
            continue
        target = tiers_dir / f"{tier}.txt"
        target.write_text("\n".join(str(value) for value in sorted(ids)) + "\n", encoding="utf-8")
        written.append(target)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="打包数据集为契约 16.1 的 Parquet")
    parser.add_argument("--holidays", type=Path, required=True)
    parser.add_argument("--caltech", type=Path, required=True)
    parser.add_argument("--copydays", type=Path, default=None,
                        help="包含 original 和可选 crop/jpeg/strong 子目录")
    parser.add_argument("--mirflickr", type=Path, help="MIRFLICKR 图像目录，提供后生成 M 档")
    parser.add_argument("--coco", type=Path, help="COCO train2017 图像目录，配合 MIRFLICKR 生成 L 档")
    parser.add_argument("--data-root", type=Path, default=Path.home() / "data")
    parser.add_argument("--results-root", type=Path, default=Path.home() / "results")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--short-side", type=int, default=SHORT_SIDE)
    parser.add_argument("--thumb-side", type=int, default=THUMB_SIDE)
    args = parser.parse_args(argv)
    if args.short_side <= 0 or args.thumb_side <= 0:
        parser.error("--short-side and --thumb-side must be positive")

    print("=== 收集文件 ===")
    holidays, holiday_stats = holidays_records(args.holidays)
    print(f"  holidays   : {holiday_stats}")
    caltech, caltech_stats = caltech_records(args.caltech)
    print(f"  caltech256 : {caltech_stats}")
    copydays, copydays_stats = copydays_records(args.copydays)
    print(f"  copydays   : {copydays_stats}")

    pairs = assign_ids(holidays + caltech + copydays)
    for src, directory in (("mirflickr", args.mirflickr), ("coco", args.coco)):
        if directory:
            photos = sorted(p for p in directory.rglob("*")
                            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
            if not photos:
                parser.error(f"{src} 目录中没有图片")
            pairs.extend(assign_ids([Record(p, src, -1, False) for p in photos]))
    by_dataset: dict[str, list[tuple[int, Record]]] = {}
    for pair in pairs:
        by_dataset.setdefault(pair[1].src, []).append(pair)
    id_lookup: dict[str, dict[int, Record]] = {
        name: {image_id: record for image_id, record in items}
        for name, items in by_dataset.items()
    }

    shards: list[dict] = []
    thumbnail_map: dict[int, str] = {}
    print(f"=== 打包 {len(pairs)} 张图到 {args.data_root} ===")
    for name, items in by_dataset.items():
        print(f"  [{name}] {len(items)} 张")
        written, mapping = pack_dataset(
            items,
            args.data_root / "parquet" / name,
            args.data_root / "thumbnails",
            args.workers,
            args.short_side,
            args.thumb_side,
        )
        shards.extend(written)
        thumbnail_map.update(mapping)

    gt_summary = write_ground_truth(
        args.results_root,
        holidays,
        id_lookup.get("holidays", {}),
        copydays,
        id_lookup.get("copydays", {}),
    )
    (args.data_root / "thumbnails_map.json").write_text(
        json.dumps({str(key): value for key, value in sorted(thumbnail_map.items())},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Only write a tier whose datasets are actually mounted: an M tier that is
    # byte-identical to S would be a lie, and the report compares tiers by size.
    available = set(by_dataset)
    tier_ids = {}
    for name, required in (
        ("S", {"holidays", "caltech256"}),
        ("M", {"holidays", "caltech256", "mirflickr"}),
        ("L", {"holidays", "caltech256", "mirflickr", "coco"}),
    ):
        if not required <= available:
            print(f"  ! 跳过 {name} 档：缺少 {sorted(required - available)}")
            continue
        tier_ids[name] = [
            image_id
            for dataset in sorted(required)
            for image_id, _ in by_dataset.get(dataset, [])
        ]
        if "copydays" in available:
            tier_ids[name].extend(image_id for image_id, _ in by_dataset["copydays"])
    tier_paths = write_tier_manifest(args.data_root / "tiers", tier_ids)
    # The small label-only files let evaluation run after moving the image shards.
    records = dict(pairs)
    for tier, members in tier_ids.items():
        ids = sorted(members)
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate image ID in tier {tier}")
        labels = pa.table({
            "id": pa.array(ids, type=pa.int64()),
            "group": pa.array([records[i].group for i in ids], type=pa.int32()),
            "is_query": [records[i].is_query for i in ids],
            "src": [records[i].src for i in ids],
        })
        pq.write_table(labels, args.data_root / f"gt_{tier}.parquet")

    total_rows = sum(entry["rows"] for entry in shards)
    total_bytes = sum(entry["bytes"] for entry in shards)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "short_side": args.short_side,
        "thumb_side": args.thumb_side,
        "jpeg_quality": JPEG_QUALITY,
        "schema": [field.name for field in SCHEMA],
        "datasets": {
            "holidays": holiday_stats,
            "caltech256": caltech_stats,
            "copydays": copydays_stats,
            "mirflickr": {"images": len(by_dataset.get("mirflickr", []))},
            "coco": {"images": len(by_dataset.get("coco", []))},
        },
        "ground_truth": gt_summary,
        "tiers": {path.stem: sum(1 for _ in path.open()) for path in tier_paths},
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "shards": shards,
        "thumbnails": len(thumbnail_map),
    }
    (args.data_root / "parquet" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"=== 完成: {total_rows} 行, {total_bytes / 1e6:.0f} MB, {len(shards)} 个分片 ===")
    print(f"  真值: {gt_summary}")
    print(f"  档位: {manifest['tiers']}  缩略图: {len(thumbnail_map)} 张")
    print(f"  清单: {args.data_root / 'parquet' / 'manifest.json'}")
    print(f"  缩略图映射: {args.data_root / 'thumbnails_map.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
