"""Export the served index for the demo -- task C-5 of handbook v3.0 section 15.

Contract of C-5 (handbook line 897):

    ========  =====================================================================
    输出      桶表、超平面 W、白化参数、库特征、``id -> 缩略图`` 映射，导出为
              ``npz + SQLite``
    要求      ``demo/providers/lsh.py`` 只读导出物：不连 Spark、不读 Parquet
    验收      ``tests/test_lsh_provider.py``：小索引上与离线 ``query_batch`` 一致
    ========  =====================================================================

Why the export is a separate step.  The offline pipeline (B-3/B-4) answers 500
queries in one Spark job; the demo answers **one** query per HTTP request, on a
laptop, with a 200 ms budget.  Those two shapes only share the artifacts, so
everything Spark-specific stays here and the provider gets a directory it can
memory-load:

``index.npz``
    ``W`` (``dim x bands*rows`` float64, the same hyperplanes ``lsh.simhash``
    draws from the derived seed), ``mu``/``P``/``eigenvalues``/``train_rows``
    (contract B-2's ``whiten_params.npz`` layout, so ``features.whiten.load_params``
    reads it unchanged -- the demo therefore whitens with the *same* code the
    offline run used), ``db_ids`` and ``db_vectors`` (unit float32, row-aligned).

``buckets.sqlite``
    ``buckets(band_key, size, ids)`` -- one row per **occupied** bucket, ``ids``
    is a little-endian ``int64`` block.  A probe is an indexed point lookup, so
    the service pays for the ``bands * (1 + m)`` buckets a query actually asks
    for instead of for the whole 4.1M-pair table.  ``images(id, thumbnail)``
    carries C-5's ``id -> 缩略图`` mapping.

``meta.json``
    ``version`` (identifies parameters *and* the data tier, as ``SearchIndex.version``
    requires), counts and the source artifact digests.

Two invariants are checked here rather than at request time, because a broken
export must fail the export, not the first demo click:

1. every library id has a thumbnail entry **and** the file exists;
2. the band keys come from ``lsh.simhash.sign_batch`` + ``lsh.banding.band_keys``
   -- the very functions B-3 calls -- so a probe in the demo and a probe in
   ``pipeline/query_batch.py`` cannot disagree.

No Spark context is created: 32k x 256 vectors is 33 MB and the numpy path takes
about a second, which also keeps this runnable on a laptop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np

from common.config import Config, load_config

__all__ = [
    "BUCKETS_SQLITE",
    "DESCRIPTION",
    "INDEX_NPZ",
    "META_JSON",
    "bucket_table",
    "default_directory",
    "export_index",
    "read_thumbnail_map",
    "read_white_features",
    "write_index_npz",
    "write_meta",
    "write_sqlite",
]

DESCRIPTION = "导出演示用 LSH 索引（契约 C-5）：桶表 + 超平面 + 白化参数 + 库特征 -> npz + SQLite"

INDEX_NPZ = "index.npz"
BUCKETS_SQLITE = "buckets.sqlite"
META_JSON = "meta.json"

#: Files this module owns inside an export directory.
ARTIFACTS = (INDEX_NPZ, BUCKETS_SQLITE, META_JSON)

#: ``buckets.ids`` is stored as little-endian int64; the provider decodes with ``<i8``.
POSTING_DTYPE = "<i8"

#: C-5 names exactly one retriever (``SimHashCandidateRetriever``), so only the
#: family whose bucket table it can probe is exportable.  MinHash/MIH would need
#: their own provider component, not a silent flag here.
SUPPORTED_ALGOS = ("simhash",)


# ---------------------------------------------------------------------------
# Reading the offline artifacts
# ---------------------------------------------------------------------------


def read_white_features(path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ids, vectors)`` of ``features/white_<model>_<tier>.parquet``.

    Rows are sorted by id so the export is byte-reproducible regardless of the
    Parquet row order the offline run happened to write.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(Path(path), columns=["id", "vec"])
    ids = np.asarray(table.column("id").to_pylist(), dtype=np.int64)
    matrix = np.asarray(table.column("vec").to_pylist(), dtype=np.float32)
    if ids.size == 0 or matrix.shape[0] != ids.size:
        raise SystemExit(f"白化特征为空或列长不一致: {path}")
    if len(set(ids.tolist())) != ids.size:
        raise SystemExit(f"白化特征里有重复 id: {path}")
    order = np.argsort(ids, kind="stable")
    return ids[order], matrix[order]


def read_thumbnail_map(path, ids) -> dict[int, str]:
    """Read ``{id: 相对路径}`` and fail if any library id is missing.

    ``RankedHit.thumbnail_url`` is contracted to be **accessible**; a library id
    without a thumbnail could only be served as a broken card, so the export
    refuses it instead of shipping a provider that 404s.
    """
    target = Path(path)
    if not target.is_file():
        raise SystemExit(f"缺少缩略图映射: {target}（先跑 data_prep.pack_parquet）")
    raw = json.loads(target.read_text(encoding="utf-8"))
    mapping = {int(key): str(value) for key, value in raw.items()}
    missing = [int(image_id) for image_id in ids if int(image_id) not in mapping]
    if missing:
        raise SystemExit(
            f"缩略图映射缺 {len(missing)} 个 id，例如 {missing[:5]}"
            f"（共 {ids.size} 个图库 id，映射里只有 {len(mapping)} 条）"
        )
    return mapping


# ---------------------------------------------------------------------------
# Bucket table
# ---------------------------------------------------------------------------


def bucket_table(keys, ids) -> dict:
    """Turn the ``(n, bands)`` band keys into a compressed bucket table.

    ``keys[i, b]`` is the bucket of image ``ids[i]`` in band ``b``; the result is
    the transposed posting list: ``posts[start[i]:start[i] + count[i]]`` holds the
    ids of bucket ``unique[i]``, ascending by id because the sort is stable and
    ``ids`` itself is sorted.

    Kept separate from :func:`write_sqlite` so the grouping arithmetic can be
    checked without opening a database.
    """
    array = np.asarray(keys, dtype=np.int64)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"band keys must be a non-empty (n, bands) array, got {array.shape}")
    owners = np.repeat(np.asarray(ids, dtype=np.int64), array.shape[1])
    if owners.size != array.size:
        raise ValueError("band keys and ids disagree about the number of images")
    flat = array.ravel()
    order = np.argsort(flat, kind="stable")
    unique, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
    return {
        "keys": unique.astype(np.int64),
        "starts": starts.astype(np.int64),
        "counts": counts.astype(np.int64),
        "postings": owners[order].astype(np.int64),
    }


def write_sqlite(path, table: dict, thumbnails: dict[int, str], meta: dict) -> Path:
    """Write ``buckets.sqlite``: the bucket table plus the thumbnail mapping."""
    target = Path(path)
    if target.exists():
        target.unlink()                     # a stale bucket may not survive a re-export
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(target)
    try:
        connection.executescript(
            """
            CREATE TABLE buckets (
                band_key INTEGER PRIMARY KEY,
                size INTEGER NOT NULL,
                ids BLOB NOT NULL
            );
            CREATE TABLE images (
                id INTEGER PRIMARY KEY,
                thumbnail TEXT NOT NULL
            );
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        keys, starts, counts = table["keys"], table["starts"], table["counts"]
        postings = table["postings"]
        connection.executemany(
            "INSERT INTO buckets VALUES (?, ?, ?)",
            (
                (int(key), int(count),
                 postings[start:start + count].astype(POSTING_DTYPE).tobytes())
                for key, start, count in zip(keys.tolist(), starts.tolist(), counts.tolist())
            ),
        )
        connection.executemany(
            "INSERT INTO images VALUES (?, ?)",
            ((int(image_id), str(value)) for image_id, value in sorted(thumbnails.items())),
        )
        connection.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            ((str(key), json.dumps(value, ensure_ascii=False)) for key, value in sorted(meta.items())),
        )
        connection.commit()
    finally:
        connection.close()
    return target


# ---------------------------------------------------------------------------
# The export
# ---------------------------------------------------------------------------


def default_directory(config: Config, algo: str, tier: str) -> Path:
    """``{results_root}/demo_index_<algo>_<tier>`` -- mirrors ``index_<algo>_<tier>``."""
    return config.results_root / f"demo_index_{algo}_{tier.lower()}"


def _digest(*arrays: np.ndarray) -> str:
    """Short digest over the arrays that decide what the service returns."""
    accumulator = hashlib.sha256()
    for array in arrays:
        accumulator.update(np.ascontiguousarray(array).tobytes())
    return accumulator.hexdigest()[:8]


def write_index_npz(path, *, hyperplanes, whitening, ids, vectors) -> Path:
    """Write ``index.npz`` (hyperplanes, whitening params, library vectors)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        W=np.asarray(hyperplanes, dtype=np.float64),
        mu=np.asarray(whitening.mean, dtype=np.float32),
        P=np.asarray(whitening.projection, dtype=np.float32),
        eigenvalues=np.asarray(whitening.eigenvalues, dtype=np.float64),
        train_rows=np.asarray([whitening.train_rows], dtype=np.int64),
        db_ids=np.asarray(ids, dtype=np.int64),
        db_vectors=np.asarray(vectors, dtype=np.float32),
    )
    return target


def write_meta(path, meta: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def export_index(
    out_dir=None,
    *,
    config: Config | None = None,
    algo: str = "simhash",
    tier: str | None = None,
    features_path=None,
    whiten_path=None,
    thumbnails_map=None,
    thumbnails_root=None,
) -> dict:
    """Export everything ``demo/providers/lsh.py`` needs into one directory.

    Defaults follow the contract paths of ``docs/路径约定.md``: the whitened
    features of the configured model, ``{results_root}/whiten_params.npz`` and
    ``{data_root}/thumbnails_map.json``.  Returns the report that is also written
    to ``meta.json``.
    """
    from features.whiten import load_params
    from lsh.banding import band_keys
    from lsh.simhash import make_hyperplanes, sign_batch
    from pipeline.build_index import params_from_config

    config = config or load_config()
    algo = str(algo).lower()
    if algo not in SUPPORTED_ALGOS:
        raise SystemExit(
            f"C-5 只导出 {SUPPORTED_ALGOS} 能查询的索引（handbook 887 只定义了 "
            f"SimHashCandidateRetriever 一个候选检索组件），收到 {algo!r}"
        )
    tier = (tier or config.tier).upper()
    params = params_from_config(config, algo)
    model = str(config.feature.get("model", "dinov2"))

    features = Path(features_path) if features_path is not None else (
        config.features_dir / f"white_{model}_{tier.lower()}.parquet"
    )
    if not features.is_file():
        raise SystemExit(f"缺少白化特征：{features}（先跑 features.whiten）")
    params_file = Path(whiten_path) if whiten_path is not None else (
        config.results_root / "whiten_params.npz"
    )
    if not params_file.is_file():
        raise SystemExit(f"缺少白化参数：{params_file}（先跑 features.whiten）")

    ids, matrix = read_white_features(features)
    whitening = load_params(params_file)
    if matrix.shape[1] != whitening.output_dim:
        raise SystemExit(
            f"白化特征 {matrix.shape[1]} 维，但白化参数输出 {whitening.output_dim} 维："
            f"{features} 与 {params_file} 不是同一次运行"
        )
    # The offline rerank normalises the broadcast matrix itself (``load_database``),
    # and the whitened parquet is already unit length; re-normalising here is a
    # no-op on that data and keeps the export correct if it ever is not.
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise SystemExit(f"白化特征里有零向量: {features}")
    vectors = (matrix / norms).astype(np.float32, copy=False)

    dimension = int(vectors.shape[1])
    hyperplanes = make_hyperplanes(dimension, params.bands, params.rows, params.seed)
    codes = sign_batch(vectors.astype(np.float64), hyperplanes, params.bands, params.rows)
    keys = band_keys(codes, params.rows)
    table = bucket_table(keys, ids)

    map_path = Path(thumbnails_map) if thumbnails_map is not None else (
        config.data_root / "thumbnails_map.json"
    )
    root = Path(thumbnails_root) if thumbnails_root is not None else config.data_root
    thumbnails = read_thumbnail_map(map_path, ids)
    absent = [image_id for image_id in ids.tolist()
              if not (root / thumbnails[int(image_id)]).is_file()]
    if absent:
        raise SystemExit(
            f"缩略图文件缺 {len(absent)} 个（根目录 {root}），例如 {absent[:5]}"
        )

    directory = Path(out_dir) if out_dir is not None else default_directory(config, algo, tier)
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)

    postings = int(table["postings"].size)
    digest = _digest(hyperplanes, whitening.mean, whitening.projection, ids)
    meta = {
        "contract": "C-5",
        "schema": 1,
        "algo": algo,
        "tier": tier,
        "model": model,
        "bands": int(params.bands),
        "rows": int(params.rows),
        "signature_bits": int(params.bands) * int(params.rows),
        "seed": int(params.seed),
        "dim": dimension,
        "images": int(ids.size),
        "bucket_pairs": postings,
        "buckets": int(table["keys"].size),
        "max_bucket": int(table["counts"].max()),
        "mean_bucket": round(float(table["counts"].mean()), 2),
        "version": (
            f"{algo}-b{params.bands}-r{params.rows}-{model}-{tier.lower()}-"
            f"n{ids.size}-{digest}"
        ),
        "digest": digest,
        "thumbnails_root": str(root.resolve()),
        "thumbnails": len(thumbnails),
        "sources": {
            "features": str(features),
            "whiten": str(params_file),
            "thumbnails_map": str(map_path),
        },
        "artifacts": list(ARTIFACTS),
    }

    write_index_npz(directory / INDEX_NPZ, hyperplanes=hyperplanes, whitening=whitening,
                    ids=ids, vectors=vectors)
    write_sqlite(directory / BUCKETS_SQLITE, table, thumbnails, meta)
    write_meta(directory / META_JSON, meta)

    report = dict(meta)
    report["directory"] = str(directory)
    report["bytes"] = {
        name: (directory / name).stat().st_size for name in ARTIFACTS
    }
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--algo", default="simhash", choices=SUPPORTED_ALGOS)
    parser.add_argument("--tier", default=None, help="档位 S/M/L，默认取 config.yaml")
    parser.add_argument("--out", type=Path, default=None,
                        help="导出目录，默认 {results_root}/demo_index_<algo>_<tier>")
    parser.add_argument("--features", type=Path, default=None, help="white_<model>_<tier>.parquet")
    parser.add_argument("--whiten", type=Path, default=None, help="whiten_params.npz")
    parser.add_argument("--thumbnails-map", type=Path, default=None, help="thumbnails_map.json")
    parser.add_argument("--thumbnails-root", type=Path, default=None,
                        help="缩略图根目录，映射里的相对路径相对于它")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config = load_config(args.config) if args.config else load_config()
    print(f"=== C-5 导出演示索引：algo={args.algo} tier={(args.tier or config.tier).upper()} ===")
    report = export_index(
        args.out, config=config, algo=args.algo, tier=args.tier,
        features_path=args.features, whiten_path=args.whiten,
        thumbnails_map=args.thumbnails_map, thumbnails_root=args.thumbnails_root,
    )
    print("=== 已完成 ===")
    print(f"  版本           : {report['version']}")
    print(f"  图库 / 桶 / 对 : {report['images']} / {report['buckets']} / {report['bucket_pairs']}")
    print(f"  桶大小 max/均值: {report['max_bucket']} / {report['mean_bucket']}")
    print(f"  目录           : {report['directory']}")
    for name, size in report["bytes"].items():
        print(f"    {name:<16} {size / 1e6:.2f} MB")
    print(f"  启动           : python -m demo.app --provider lsh --index-dir {report['directory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
