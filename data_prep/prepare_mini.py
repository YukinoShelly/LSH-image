"""Recreate the fixed 1,594-image development gallery used for E1 and E7."""
import argparse
import json
from pathlib import Path

from data_prep.pack_parquet import (
    assign_ids, caltech_records, holidays_records, pack_dataset, write_ground_truth,
    write_tier_manifest,
)

# The original development sample contains 2 or 3 images per selected group.
HOLIDAYS = {
    1000: 3, 1001: 2, 1090: 2, 1109: 2, 1113: 2, 1248: 3, 1272: 3, 1293: 2,
    1294: 2, 1299: 2, 1300: 2, 1301: 3, 1306: 2, 1336: 3, 1341: 2, 1349: 2,
    1372: 2, 1374: 2, 1411: 2, 1421: 2, 1422: 2, 1423: 3, 1430: 2, 1433: 2,
    1434: 2, 1435: 2, 1442: 2, 1444: 3, 1446: 2, 1456: 2, 1492: 2, 1493: 3,
    1499: 2,
}
CALTECH = {9, 15, 22, 24, 25, 26, 28, 30, 41, 56, 57, 60, 62, 64, 73, 84, 86, 103,
           105, 107, 113, 129, 132, 145, 147, 152, 154, 158, 167, 187, 204, 207, 241,
           245, 250, 251, 252, 257}


def select(holidays, caltech):
    names = {f"{group}{index:02d}" for group, size in HOLIDAYS.items() for index in range(size)}
    queries = [r for r in holidays if r.path.stem in names]
    image_names = {f"{category:03d}_{index:04d}" for category in CALTECH for index in range(1, 41)}
    negatives = [r for r in caltech if r.path.stem in image_names]
    if (len(queries), sum(r.is_query for r in queries), len(negatives)) != (74, 33, 1520):
        raise ValueError("MINI 样本不完整，请核对 Holidays 与 Caltech 目录")
    return queries, negatives


def main():
    parser = argparse.ArgumentParser(description="按固定清单复现开发集")
    parser.add_argument("--holidays", type=Path, required=True)
    parser.add_argument("--caltech", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/mini"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    queries, negatives = select(holidays_records(args.holidays)[0], caltech_records(args.caltech)[0])
    mapping = {}
    for name, records in (("holidays", queries), ("caltech256", negatives)):
        pairs = assign_ids(records)
        _, thumbs = pack_dataset(pairs, args.out / "parquet" / name, args.out / "thumbnails",
                                 args.workers, 256, 256)
        mapping.update(thumbs)
    (args.out / "thumbnails_map.json").write_text(json.dumps(mapping, indent=2))
    write_tier_manifest(args.out / "tiers", {"MINI": list(mapping)})
    write_ground_truth(args.out / "results", queries, dict(assign_ids(queries)), [], {})


if __name__ == "__main__":
    main()
