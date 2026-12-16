"""Package the offline SimHash index for the Flask app (handbook C-5)."""
from __future__ import annotations

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from common.config import load_config
from features.whiten import load_params
from lsh.banding import band_keys
from lsh.simhash import make_hyperplanes, sign_batch
from pipeline.build_index import params_from_config
from .providers.interfaces import QueryImage


def _bucket_rows(ids, vectors, planes, params, buckets):
    """Import B-3 Parquet, or rebuild identical keys from the same feature file."""
    bands, rows = params.bands, params.rows
    if buckets is None:
        for start in range(0, len(ids), 512):
            codes = sign_batch(vectors[start:start + 512], planes, bands, rows)
            for image_id, keys in zip(ids[start:], band_keys(codes, rows)):
                for key in keys:
                    yield int(key), int(image_id)
        return

    # B-3 does not store its seed in Parquet. Verify every key before publishing
    # so a stale index cannot silently be paired with different hyperplanes.
    positions = {int(i): n for n, i in enumerate(ids)}
    expected = np.concatenate([
        sign_batch(vectors[i:i + 512], planes, bands, rows)
        for i in range(0, len(ids), 512)
    ])
    for batch in ds.dataset(buckets, format="parquet").to_batches(columns=["band_key", "id"]):
        for key, image_id in zip(batch[0].to_pylist(), batch[1].to_pylist()):
            band = key >> rows
            if (image_id not in positions or not 0 <= band < bands or
                    expected[positions[image_id], band] != key & ((1 << rows) - 1)):
                raise ValueError("桶表与特征、分带参数或随机种子不匹配")
            yield key, image_id


def _pictures(data_root, ids, examples):
    """Only ship selected packed queries and registered JPEG thumbnails."""
    mapping = json.loads((data_root / "thumbnails_map.json").read_text(encoding="utf-8"))
    if len(set(examples)) != len(examples) or not set(examples).issubset(ids.tolist()):
        raise ValueError("样例 ID 重复或不在特征表中")
    # Keep hashes for self-exclusion even when an image is not a UI example.
    # Only the selected examples need a second full-resolution copy.
    packed, hashes = {}, {}
    wanted = set(ids.tolist())
    shards = sorted((data_root / "parquet").glob("**/*.parquet"))
    if shards:
        dataset = ds.dataset(shards, format="parquet")
        for batch in dataset.to_batches(columns=["id", "bytes"], batch_size=128):
            for image_id, blob in zip(batch[0].to_pylist(), batch[1].to_pylist()):
                if image_id in wanted:
                    hashes[image_id] = sha256(blob).digest()
                    if image_id in examples:
                        packed[image_id] = blob
    if len(packed) != len(examples):
        raise ValueError("未找到指定样例的打包原图")
    for image_id in ids.tolist():
        path = (data_root / mapping[str(image_id)]).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"缩略图超出数据目录: {image_id}")
        thumb = path.read_bytes()
        if QueryImage.from_bytes(thumb).format != "JPEG":
            raise ValueError(f"需要 JPEG 缩略图: {image_id}")
        original = packed.get(image_id)
        if original is not None and QueryImage.from_bytes(original).format != "JPEG":
            raise ValueError(f"需要 JPEG 查询图: {image_id}")
        yield (image_id, thumb, sha256(thumb).digest(), original,
               hashes.get(image_id),
               examples.index(image_id) if original else None)


def export_index(out, *, features, whitening, data_root, params, tier, model,
                 sizes, probes, examples=(), buckets=None, weight_version=""):
    """Write a new, self-contained directory. Never overwrite a live index."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"输出目录已存在，请指定新目录: {out}")
    if params.algo != "simhash" or not 0 <= probes <= params.rows:
        raise ValueError("需要合法的 SimHash 参数和探针数")
    if not sizes or any(int(s) <= 0 for s in sizes):
        raise ValueError("缺少有效的特征裁剪尺寸")
    table = pq.read_table(features, columns=["id", "vec"])
    ids = np.asarray(table["id"], dtype=np.int64)
    vectors = np.asarray(table["vec"].to_pylist(), dtype=np.float32)
    transform = load_params(whitening)
    if not len(ids) or len(np.unique(ids)) != len(ids) or np.any(ids < 0):
        raise ValueError("图库 ID 必须非负、非空且唯一")
    if (vectors.shape != (len(ids), transform.output_dim)
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
            or not np.isfinite(transform.projection).all() or not np.isfinite(transform.mean).all()):
        raise ValueError("白化参数与特征不匹配，或特征未归一化")
    planes = make_hyperplanes(transform.output_dim, params.bands, params.rows, params.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "index"
        staging.mkdir()
        arrays = staging / "index.npz"
        np.savez(arrays, ids=ids, vectors=vectors, W=planes, mu=transform.mean,
                 P=transform.projection, eigenvalues=transform.eigenvalues,
                 train_rows=transform.train_rows, model=model, sizes=sizes,
                 weight_version=weight_version, tier=tier, bands=params.bands,
                 rows=params.rows, seed=params.seed, probes=probes)
        with closing(sqlite3.connect(staging / "index.sqlite3")) as db, db:
            db.executescript("""
                CREATE TABLE metadata (format INTEGER, arrays_sha256 TEXT);
                CREATE TABLE photos (id INTEGER PRIMARY KEY, thumb BLOB NOT NULL,
                    thumb_hash BLOB NOT NULL, example BLOB, packed_hash BLOB, position INTEGER);
                CREATE TABLE buckets (key INTEGER, id INTEGER, PRIMARY KEY (key, id)) WITHOUT ROWID;
            """)
            db.execute("INSERT INTO metadata VALUES (1, ?)", (sha256(arrays.read_bytes()).hexdigest(),))
            db.executemany("INSERT INTO photos VALUES (?,?,?,?,?,?)",
                           _pictures(Path(data_root).resolve(), ids, list(examples)))
            db.executemany("INSERT INTO buckets VALUES (?,?)",
                           _bucket_rows(ids, vectors, planes, params, buckets))
            if db.execute("SELECT count(*) FROM buckets").fetchone()[0] != len(ids) * params.bands:
                raise ValueError("桶表不完整")
            db.execute("CREATE INDEX by_thumb ON photos(thumb_hash)")
            db.execute("CREATE INDEX by_packed ON photos(packed_hash)")
        staging.rename(out)
    return len(ids)


def main(argv=None):
    parser = argparse.ArgumentParser(description="导出供网页检索的 SimHash 索引包")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tier")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--features", type=Path, help="白化特征，与提取阶段的 meta.json 同目录")
    parser.add_argument("--whitening", type=Path)
    parser.add_argument("--buckets", type=Path, help="B-3 保存的 index_simhash_<tier> 目录")
    parser.add_argument("--example-ids", type=int, nargs="+", default=[])
    parser.add_argument("--bands", type=int)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--probes", type=int, choices=[0, 1, 2])
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    tier = (args.tier or cfg.tier).upper()
    model = cfg.feature["model"]
    features = args.features or cfg.features_dir / f"white_{model}_{tier.lower()}.parquet"
    records = json.loads(features.with_name("meta.json").read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = [records]
    matches = [x for x in records if x["model"] == model and x["tier"].upper() == tier]
    if len(matches) != 1:
        parser.error(f"meta.json 需要一条 {model} / {tier} 的提取记录")
    meta = matches[0]
    count = export_index(
        args.out, features=features, data_root=args.data_root or cfg.data_root,
        whitening=args.whitening or cfg.results_root / "whiten_params.npz",
        params=params_from_config(cfg, "simhash", bands=args.bands, rows=args.rows),
        probes=cfg.simhash["multiprobe_m"] if args.probes is None else args.probes,
        tier=tier, model=model, sizes=meta["crop_sizes"], weight_version=meta["weight_version"],
        examples=args.example_ids, buckets=args.buckets,
    )
    print(f"{tier} · {model} · {count} 张图片 · 已导出到 {args.out}")


if __name__ == "__main__":
    main()
