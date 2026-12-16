"""Prepare an isolated Copydays evaluation set and explicit compression/crop controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from data_prep.pack_parquet import (
    assign_ids, copydays_records, pack_dataset, Record, SHORT_SIDE, write_ground_truth,
)


def add_controls(records, directory):
    """Generate labelled stress tests only for families missing from the distribution."""
    available = {row.attack for row in records}
    for row in records:
        if row.attack:
            continue
        with Image.open(row.path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            # Apply JPEG compression to the working-size image, before the common packer.
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            for kind, levels in (("crop", (10, 25, 40)), ("jpeg", (15, 40, 65))):
                if kind in available:
                    continue
                for level in levels:
                    target = directory / f"{kind}_{level}" / row.path.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    variant = image
                    if kind == "crop":
                        w, h = image.size
                        x, y = round(w * level / 200), round(h * level / 200)
                        variant = image.crop((x, y, w - x, h - y))
                    variant.save(target, "JPEG", quality=level if kind == "jpeg" else 92)
                    yield Record(target, "copydays", row.group, False, f"control_{kind}")


def prepare(raw, out, controls=False, workers=4):
    originals, stats = copydays_records(raw)
    if not stats.get("originals"):
        raise ValueError("缺少 Copydays 原图")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        extra = list(add_controls(originals, Path(temp))) if controls else []
        pairs = assign_ids(originals + extra)
        _, mapping = pack_dataset(pairs, out / "parquet/copydays", out / "thumbnails",
                                  workers, SHORT_SIDE, 288)
        (out / "thumbnails_map.json").write_text(json.dumps(mapping, indent=2))
        summary = write_ground_truth(out, [], {}, originals + extra, dict(pairs))
        meta = {str(i): {"file": str(row.path.relative_to(temp if row.attack.startswith("control_") else raw)),
                         "group": row.group, "attack": row.attack} for i, row in pairs}
        (out / "samples.json").write_text(json.dumps(meta, indent=2))
        print(summary["copydays"], "official", len(originals), "controls", len(extra))


def main():
    parser = argparse.ArgumentParser(description="独立打包 Copydays 近重复检测集")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--controls", action="store_true", help="对缺失的 crop/jpeg 系列生成独立标注的对照组")
    args = parser.parse_args()
    prepare(args.raw, args.out, args.controls, args.workers)


if __name__ == "__main__":
    main()
