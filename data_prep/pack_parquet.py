"""Pack Holidays + Caltech-256 into the Parquet layout of handbook section 4.2.

Run from the repository root:

    python -m data_prep.pack_parquet \
        --holidays ~/data/raw/holidays \
        --caltech ~/data/raw/caltech256 \
        --out ~/data/parquet/s

What it does, following the handbook rules:

* **orientation** - ``ImageOps.exif_transpose`` first, because Holidays contains
  sideways photos (4.2 rule 1);
* **scaling** - the short side is scaled down to ``--short-side`` (default 256),
  never up, and the result is re-encoded as JPEG (4.2 rule 2);
* **schema** - ``id:long, src:string, group:int, is_query:bool, bytes:binary``
  in files of roughly 128-256 MB (4.2 rule 3);
* **ground truth** - Holidays groups come from the shipped
  ``groundtruth.json`` (500 queries with their positives) rather than from
  parsing filenames, so the labels are authoritative; Caltech-256 images are
  interference and get ``group = -1`` (4.2 rule 4);
* **ids** - ``id = dataset_prefix * 10**7 + running_index`` giving one global
  integer key space (4.2 rule 5).

The script is idempotent: it writes into ``--out`` and reports what it wrote, so
re-running on the same inputs reproduces the same files (row order is
deterministic: sorted paths, then the ground-truth groups).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

SHORT_SIDE = 256
JPEG_QUALITY = 92
ROWS_PER_FILE = 8_000
ID_SCALE = 10_000_000
DATASET_PREFIX = {"holidays": 1, "caltech256": 2}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

SCHEMA = pa.schema(
    [
        ("id", pa.int64()),
        ("src", pa.string()),
        ("group", pa.int32()),
        ("is_query", pa.bool_()),
        ("bytes", pa.binary()),
    ]
)


@dataclass(frozen=True)
class Record:
    path: Path
    src: str
    group: int
    is_query: bool


def _encode(path: Path, short_side: int = SHORT_SIDE) -> bytes:
    """Decode, orient, scale down and re-encode one image as JPEG."""
    with Image.open(path) as image:
        oriented = ImageOps.exif_transpose(image).convert("RGB")
        width, height = oriented.size
        scale = short_side / min(width, height)
        if scale < 1.0:
            oriented = oriented.resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                Image.LANCZOS,
            )
        buffer = io.BytesIO()
        oriented.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def holidays_records(directory: Path) -> tuple[list[Record], dict]:
    """Ground truth from ``groundtruth.json``; leftovers fall back to the filename."""
    images_dir = directory / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"missing Holidays images directory: {images_dir}")
    truth_path = directory / "groundtruth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.is_file() else {}

    labelled: dict[str, tuple[int, bool]] = {}
    groups = 0
    for key in sorted(truth, key=lambda item: int(item)):
        entry = truth[key]
        group = int(key)
        groups += 1
        labelled.setdefault(entry["query"], (group, True))
        for name in entry["similar"]:
            labelled.setdefault(name, (group, False))

    records: list[Record] = []
    uncovered: list[str] = []
    for path in sorted(images_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        name = path.name
        if name in labelled:
            group, is_query = labelled[name]
        else:
            stem = path.stem
            if len(stem) < 6 or not stem[:4].isdigit():
                raise SystemExit(f"cannot derive a group from Holidays name: {name}")
            group, is_query = int(stem[:4]), stem[4:6] == "00"
            uncovered.append(name)
        records.append(Record(path, "holidays", group, is_query))

    stats = {
        "ground_truth_groups": groups,
        "images": len(records),
        "queries": sum(1 for record in records if record.is_query),
        "positives": sum(1 for record in records if not record.is_query),
        "uncovered_images": len(uncovered),
        "uncovered_sample": uncovered[:10],
    }
    return records, stats


def caltech_records(directory: Path) -> tuple[list[Record], dict]:
    """Every Caltech-256 image is interference: ``group = -1``."""
    roots = sorted(path for path in directory.iterdir() if path.is_dir())
    if len(roots) > 1:
        preferred = [path for path in roots if path.name == "256_ObjectCategories"]
        chosen = preferred[0] if preferred else roots[0]
        duplicates = [path.name for path in roots if path != chosen]
        print(f"  ! 多个顶层目录，使用 {chosen.name}，忽略 {duplicates}")
    elif roots:
        chosen = roots[0]
    else:
        raise SystemExit(f"no category directories under {directory}")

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


def assign_ids(records: list[Record]) -> list[tuple[int, Record]]:
    """Global integer ids ``prefix * 10**7 + index``, one sequence per dataset."""
    counters: dict[str, int] = {}
    pairs: list[tuple[int, Record]] = []
    for record in records:
        index = counters.get(record.src, 0)
        counters[record.src] = index + 1
        pairs.append((DATASET_PREFIX[record.src] * ID_SCALE + index, record))
    return pairs


def pack(pairs: list[tuple[int, Record]], out_dir: Path, workers: int, short_side: int) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("part-*.parquet"):
        stale.unlink()

    written: list[dict] = []
    rows: list[dict] = []
    started = time.time()

    def flush() -> None:
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        target = out_dir / f"part-{len(written):03d}.parquet"
        pq.write_table(table, target, compression="zstd")
        written.append(
            {
                "file": target.name,
                "rows": table.num_rows,
                "bytes": target.stat().st_size,
                "first_id": rows[0]["id"],
                "last_id": rows[-1]["id"],
            }
        )
        rows.clear()

    paths = [record.path for _, record in pairs]
    encode = partial(_encode, short_side=short_side)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, ((row_id, record), data) in enumerate(
            zip(pairs, pool.map(encode, paths, chunksize=32)), start=1
        ):
            rows.append(
                {
                    "id": row_id,
                    "src": record.src,
                    "group": record.group,
                    "is_query": record.is_query,
                    "bytes": data,
                }
            )
            if len(rows) >= ROWS_PER_FILE:
                flush()
            if done % 5_000 == 0:
                rate = done / max(time.time() - started, 1e-9)
                print(f"  ... {done}/{len(pairs)} 张（{rate:.0f} 张/秒）")
    flush()
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Pack Holidays + Caltech-256 into Parquet")
    parser.add_argument("--holidays", type=Path, required=True, help="Holidays 目录（含 images/ 与 groundtruth.json）")
    parser.add_argument("--caltech", type=Path, required=True, help="Caltech-256 目录（含 256_ObjectCategories/）")
    parser.add_argument("--out", type=Path, required=True, help="输出目录")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--short-side", type=int, default=SHORT_SIDE)
    args = parser.parse_args(argv)

    if args.short_side <= 0:
        parser.error("--short-side must be positive")

    print("=== 收集文件 ===")
    holidays, holidays_stats = holidays_records(args.holidays)
    print(f"  holidays: {holidays_stats}")
    caltech, caltech_stats = caltech_records(args.caltech)
    print(f"  caltech256: {caltech_stats}")

    pairs = assign_ids(holidays + caltech)
    print(f"=== 打包 {len(pairs)} 张图到 {args.out}（短边 {args.short_side}，JPEG q{JPEG_QUALITY}）===")
    written = pack(pairs, args.out, args.workers, args.short_side)

    total_rows = sum(entry["rows"] for entry in written)
    total_bytes = sum(entry["bytes"] for entry in written)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "short_side": SHORT_SIDE,
        "jpeg_quality": JPEG_QUALITY,
        "schema": [field.name for field in SCHEMA],
        "datasets": {"holidays": holidays_stats, "caltech256": caltech_stats},
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "files": written,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"=== 完成: {total_rows} 行, {total_bytes / 1e6:.0f} MB, {len(written)} 个文件 ===")
    for entry in written:
        print(f"  {entry['file']}: {entry['rows']} 行, {entry['bytes'] / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
