"""PCA whitening: the single-process reference plus the distributed fit.

Handbook section 5.2 defines the transform and section 7.2 fixes how it must be
computed on the cluster:

    x <- L2(x)
    mu = mean(x),  C = E[(x - mu)(x - mu)^T]     <- RDD mapPartitions + treeReduce
    C = U L U^T                                  <- numpy.linalg.eigh on the driver
    P = U_D * L_D^(-1/2)                         <- keep the top D = 256 directions
    x_hat = L2((x - mu) @ P)

Two things the handbook is explicit about, and which this module enforces:

* **whitening is learned on interference images only** (Caltech-256 here), never
  on Holidays, or the held-out queries leak into the transform (section 5.2);
* after whitening the features are centred, which is what makes SimHash useful:
  without centring every bit collides with probability >= 0.5 and the candidate
  set explodes (appendix B, item 2). :func:`mean_pairwise_cosine` is provided so
  the report can show that number before and after.

The single-process fit exists for two reasons: it is the reference the Spark fit
is tested against, and it lets a laptop reproduce the same numbers in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

__all__ = [
    "WHITEN_EPS",
    "Whitening",
    "fit",
    "fit_spark",
    "l2_normalize",
    "load_params",
    "mean_pairwise_cosine",
    "save_params",
    "save_white_parquet",
    "transform",
    "transform_rdd",
]

WHITEN_EPS = 1e-6
DEFAULT_OUTPUT_DIM = 256


def l2_normalize(matrix) -> np.ndarray:
    """Row-wise L2 normalization; raises instead of silently dividing by zero."""
    values = np.asarray(matrix, dtype=np.float32)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("a vector has zero norm; cannot L2-normalize")
    out = values / norms
    return out[0] if single else out


@dataclass(frozen=True)
class Whitening:
    """A fitted whitening transform: ``x -> L2((x - mean) @ projection)``."""

    mean: np.ndarray
    projection: np.ndarray
    eigenvalues: np.ndarray
    train_rows: int

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float32)
        projection = np.asarray(self.projection, dtype=np.float32)
        eigenvalues = np.asarray(self.eigenvalues, dtype=np.float64)
        if mean.ndim != 1 or mean.size == 0:
            raise ValueError("mean must be a non-empty 1-D array")
        if projection.ndim != 2 or projection.shape[0] != mean.size:
            raise ValueError("projection must be (input_dim, output_dim)")
        if eigenvalues.shape != (projection.shape[1],):
            raise ValueError("eigenvalues must match the projection width")
        if self.train_rows <= 0:
            raise ValueError("train_rows must be positive")
        for array in (mean, projection, eigenvalues):
            array.setflags(write=False)

    @property
    def input_dim(self) -> int:
        return int(self.mean.size)

    @property
    def output_dim(self) -> int:
        return int(self.projection.shape[1])

    @property
    def explained_variance_ratio(self) -> float:
        total = float(self.eigenvalues.sum())
        return 1.0 if total <= 0 else float(self.eigenvalues.sum() / total)

    def transform(self, vectors) -> np.ndarray:
        """Whiten a batch (or one vector) and return L2-normalized float32."""
        values = np.asarray(vectors, dtype=np.float32)
        single = values.ndim == 1
        if single:
            values = values[None, :]
        if values.ndim != 2 or values.shape[1] != self.input_dim:
            raise ValueError(
                f"expected vectors with {self.input_dim} components, got {values.shape}"
            )
        centred = values - self.mean
        whitened = centred @ self.projection
        norms = np.linalg.norm(whitened, axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise ValueError("a whitened vector has zero norm")
        out = (whitened / norms).astype(np.float32, copy=False)
        return out[0] if single else out

    def to_dict(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "train_rows": int(self.train_rows),
            "eps": WHITEN_EPS,
            "top_eigenvalue": float(self.eigenvalues[0]) if self.eigenvalues.size else None,
            "bottom_eigenvalue": float(self.eigenvalues[-1]) if self.eigenvalues.size else None,
        }

    def save(self, directory: Path, name: str) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"whitening_{name}.npz"
        np.savez(target, mean=self.mean, projection=self.projection,
                 eigenvalues=self.eigenvalues, train_rows=np.array([self.train_rows]))
        (directory / f"whitening_{name}.json").write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return target

    @classmethod
    def load(cls, path) -> "Whitening":
        with np.load(Path(path)) as data:
            return cls(
                mean=data["mean"] if "mean" in data.files else data["mu"],
                projection=data["projection"] if "projection" in data.files else data["P"],
                eigenvalues=data["eigenvalues"],
                train_rows=int(data["train_rows"][0]),
            )


# ---------------------------------------------------------------------------
# Contract names (handbook v3.0, task B-2)
# ---------------------------------------------------------------------------


def save_params(path, whitening: Whitening, train_ids=None) -> Path:
    """Write ``results/whiten_params.npz`` with ``mu`` and ``P`` (contract B-2).

    The contract names the two arrays ``mu`` and ``P``; the eigenvalues and a
    digest of the training ids ride along so a run can be audited without
    re-reading the whole feature file.
    """
    import hashlib

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = ""
    if train_ids is not None:
        values = np.asarray(train_ids, dtype=np.int64)
        digest = hashlib.sha256(values.tobytes()).hexdigest()
    np.savez(
        target,
        mu=whitening.mean,
        P=whitening.projection,
        eigenvalues=whitening.eigenvalues,
        train_rows=np.array([whitening.train_rows], dtype=np.int64),
        train_ids_sha256=np.array([digest]),
    )
    return target


def load_params(path) -> Whitening:
    """Read the ``mu``/``P`` pair written by :func:`save_params`."""
    with np.load(Path(path)) as data:
        return Whitening(
            mean=data["mu"],
            projection=data["P"],
            eigenvalues=data["eigenvalues"],
            train_rows=int(data["train_rows"][0]),
        )


def save_white_parquet(path, ids, matrix) -> dict:
    """Write ``features/white_<model>_<tier>.parquet`` with ``id`` and ``vec``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("id", pa.int64()), ("vec", pa.list_(pa.float32()))])
    table = pa.Table.from_pylist(
        [{"id": int(image_id), "vec": np.asarray(vector, dtype=np.float32).tolist()}
         for image_id, vector in zip(ids, matrix)],
        schema=schema,
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, compression="zstd")
    return {"output": str(target), "rows": table.num_rows, "bytes": target.stat().st_size}


def _read_image_meta(parquet_dirs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ``(id, src, group)`` from the packed shards without touching pixels."""
    import pyarrow.parquet as pq

    ids, sources, groups = [], [], []
    for directory in parquet_dirs:
        for shard in sorted(Path(directory).glob("part-*.parquet")):
            table = pq.read_table(shard, columns=["id", "src", "group"])
            ids.append(np.asarray(table.column("id").to_pylist(), dtype=np.int64))
            sources.extend(table.column("src").to_pylist())
            groups.append(np.asarray(table.column("group").to_pylist(), dtype=np.int32))
    return np.concatenate(ids), np.asarray(sources), np.concatenate(groups)


def build_white_features(config, model: str | None = None, tier: str | None = None,
                         local: bool = True, spark_master: str | None = None) -> dict:
    """B-2 pipeline: fit on interference, then whiten and store the whole library.

    Steps, exactly as handbook 7.2 orders them: read the raw features, restrict
    the training set to interference datasets (``group == -1``, never Holidays),
    accumulate ``(n, sum(x), X^T X)`` per partition with ``treeReduce``, decompose
    with ``eigh``, then broadcast ``mu``/``P`` and whiten every vector.

    Writes the two contract artefacts:
    ``results/whiten_params.npz`` (``mu``, ``P``) and
    ``features/white_<model>_<tier>.parquet`` (``id``, ``vec``).
    """
    tier = (tier or config.tier).lower()
    model = model or str(config.feature.get("model", "dinov2"))
    dim = int(config.feature.get("whiten_dim", 256))
    raw_path = config.features_dir / f"raw_{model}_{tier}.parquet"
    if not raw_path.is_file():
        raise SystemExit(f"缺少原始特征 {raw_path}（先跑 features.extract）")

    import pyarrow.parquet as pq

    table = pq.read_table(raw_path, columns=["id", "vec"])
    ids = np.asarray(table.column("id").to_pylist(), dtype=np.int64)
    matrix = np.asarray(table.column("vec").to_pylist(), dtype=np.float32)
    meta_ids, sources, groups = _read_image_meta(config.parquet_dirs(tier))
    lookup = {int(image_id): index for index, image_id in enumerate(meta_ids)}
    order = np.array([lookup[int(image_id)] for image_id in ids], dtype=np.int64)
    groups, sources = groups[order], sources[order]

    train_datasets = set(config.feature.get("train_datasets", ["caltech256"]))
    train_mask = (groups == -1) & np.isin(sources, list(train_datasets))
    if not train_mask.any():
        raise SystemExit(f"没有可用的干扰图（group=-1 且 src ∈ {sorted(train_datasets)}）")
    train_ids, train_matrix = ids[train_mask], matrix[train_mask]
    print(f"=== 白化 {model}（{matrix.shape[1]} 维 → {dim} 维）===")
    print(f"  训练集: {train_mask.sum()} 张干扰图（{sorted(train_datasets)}），"
          f"源分布 { {name: int((sources[train_mask] == name).sum()) for name in sorted(train_datasets)} }")

    before = mean_pairwise_cosine(matrix)
    if local:
        fitted = fit(train_matrix, dim=dim)
        print(f"  拟合方式: 单进程参考实现")
    else:
        from common.spark_session import create_context

        context = create_context(config=config, local=False, master=spark_master,
                                 app_name="whiten")
        try:
            pairs = context.parallelize(list(zip(train_ids.tolist(), train_matrix)), 
                                        int(config.index.get("partitions", 8)))
            fitted = fit_spark(context, pairs, dim=dim,
                               partitions=int(config.index.get("partitions", 8)))
        finally:
            context.stop()
        print(f"  拟合方式: Spark treeReduce（partitions={config.index.get('partitions', 8)}）")

    whitened = transform(matrix, fitted)
    after = mean_pairwise_cosine(whitened)
    params_path = save_params(config.results_root / "whiten_params.npz", fitted, train_ids)
    white_path = config.features_dir / f"white_{model}_{tier}.parquet"
    info = save_white_parquet(white_path, ids, whitened)
    summary = {
        "model": model,
        "tier": tier,
        "input_dim": fitted.input_dim,
        "output_dim": fitted.output_dim,
        "train_rows": fitted.train_rows,
        "train_datasets": sorted(train_datasets),
        "mean_cosine_before": round(before, 6),
        "mean_cosine_after": round(after, 6),
        "params": str(params_path),
        "white_features": {**info, "output": str(white_path)},
        "fit": "single-process" if local else "spark-treeReduce",
    }
    (config.results_root / f"whiten_{model}_{tier}_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"  随机对平均余弦: {before:+.4f} → {after:+.4f}")
    print(f"  参数: {params_path}（mu {fitted.mean.shape}, P {fitted.projection.shape}）")
    print(f"  白化特征: {white_path}（{info['rows']} 行, {info['bytes'] / 1e6:.1f} MB）")
    return summary


def main(argv=None) -> int:
    """CLI: ``python -m features.whiten --config conf/config.yaml [--spark]``."""
    import argparse

    from common.config import load_config

    parser = argparse.ArgumentParser(description="分布式 PCA 白化（契约 B-2）")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--spark", dest="spark", action="store_true",
                        help="用 Spark treeReduce 拟合（手册 7.2 要求的方式）")
    parser.add_argument("--local", dest="spark", action="store_false")
    parser.add_argument("--master", default=None)
    parser.set_defaults(spark=False)
    args = parser.parse_args(argv)

    config = load_config(args.config) if args.config else load_config()
    build_white_features(config, model=args.model, tier=args.tier,
                         local=not args.spark, spark_master=args.master)
    return 0






def _eigen_transform(
    covariance: np.ndarray, dim: int, eps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(projection, eigenvalues)`` for the top ``dim`` whitened directions."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    dim = min(int(dim), covariance.shape[0])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:dim]
    selected = np.maximum(eigenvalues[order], 0.0)
    projection = eigenvectors[:, order] / np.sqrt(selected + eps)
    # Eigenvectors are defined up to a sign; pin it from the largest-magnitude
    # loading so the single-process and distributed fits agree elementwise
    # instead of differing by an arbitrary per-column flip.
    pivot = np.argmax(np.abs(projection), axis=0)
    signs = np.sign(projection[pivot, np.arange(dim)])
    signs[signs == 0] = 1.0
    return projection * signs, eigenvalues[order]


def fit(
    matrix,
    dim: int = DEFAULT_OUTPUT_DIM,
    eps: float = WHITEN_EPS,
    chunk: int = 8192,
) -> Whitening:
    """Single-process fit: same arithmetic as section 7.2, accumulated in blocks."""
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("matrix must be a non-empty 2-D array")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix contains non-finite values")
    rows, columns = values.shape
    total = np.zeros(columns, dtype=np.float64)
    outer = np.zeros((columns, columns), dtype=np.float64)
    for start in range(0, rows, chunk):
        block = np.asarray(values[start:start + chunk], dtype=np.float64)
        total += block.sum(axis=0)
        outer += block.T @ block
    mean = total / rows
    covariance = outer / rows - np.outer(mean, mean)
    if not np.any(covariance > 0):
        raise ValueError("training data has no variance; whitening is undefined")
    projection, eigenvalues = _eigen_transform(covariance, dim, eps)
    return Whitening(
        mean=mean.astype(np.float32),
        projection=projection.astype(np.float32),
        eigenvalues=eigenvalues,
        train_rows=rows,
    )


def _add_stats(left, right):
    return (
        left[0] + right[0],
        left[1] + right[1],
        left[2] + right[2],
    )


def fit_spark(
    sc,
    pairs_rdd,
    dim: int = DEFAULT_OUTPUT_DIM,
    eps: float = WHITEN_EPS,
    partitions: int | None = None,
    depth: int = 2,
) -> Whitening:
    """Distributed fit following handbook 7.2: mapPartitions -> treeReduce -> eigh."""
    def part_stats(rows):
        vectors = [np.asarray(vector, dtype=np.float64) for _, vector in rows]
        if not vectors:
            return iter(())
        block = np.vstack(vectors)
        return iter([(block.shape[0], block.sum(axis=0), block.T @ block)])

    # Defined locally so cloudpickle serialises the reducer by value: a
    # module-level function is pickled by reference and makes the executor fail
    # with ModuleNotFoundError unless the project was shipped with addPyFile.
    def add_stats(left, right):
        return (left[0] + right[0], left[1] + right[1], left[2] + right[2])

    rdd = pairs_rdd if partitions is None else pairs_rdd.repartition(int(partitions))
    count, summed, outer = rdd.mapPartitions(part_stats).treeReduce(add_stats, depth=depth)
    mean = np.asarray(summed, dtype=np.float64) / count
    covariance = np.asarray(outer, dtype=np.float64) / count - np.outer(mean, mean)
    if not np.any(covariance > 0):
        raise ValueError("training data has no variance; whitening is undefined")
    projection, eigenvalues = _eigen_transform(covariance, dim, eps)
    return Whitening(
        mean=mean.astype(np.float32),
        projection=projection.astype(np.float32),
        eigenvalues=eigenvalues,
        train_rows=int(count),
    )


def transform(matrix, whitening: Whitening, chunk: int = 8192) -> np.ndarray:
    """Whiten a whole matrix in blocks to keep the peak memory bounded."""
    values = np.asarray(matrix)
    if values.ndim != 2:
        raise ValueError("matrix must be 2-D")
    if values.shape[1] != whitening.input_dim:
        raise ValueError(
            f"expected {whitening.input_dim} columns, got {values.shape[1]}"
        )
    out = np.empty((values.shape[0], whitening.output_dim), dtype=np.float32)
    for start in range(0, values.shape[0], chunk):
        out[start:start + chunk] = whitening.transform(values[start:start + chunk])
    return out


def transform_rdd(sc, pairs_rdd, whitening: Whitening):
    """Whiten an ``(id, vector)`` RDD with the broadcast transform (handbook 7.2)."""
    mean = sc.broadcast(whitening.mean)
    projection = sc.broadcast(whitening.projection)

    def whiten(rows):
        for key, vector in rows:
            z = (np.asarray(vector, dtype=np.float32) - mean.value) @ projection.value
            norm = float(np.linalg.norm(z))
            if norm <= 0:
                raise ValueError(f"vector {key!r} whitened to zero norm")
            yield key, (z / norm).astype(np.float32)

    return pairs_rdd.mapPartitions(whiten)


def mean_pairwise_cosine(vectors, samples: int = 4000, seed: int = 0) -> float:
    """Mean cosine of random pairs -- handbook appendix B item 2 in one number.

    Before whitening this sits well above 0 (deep features share a common
    direction); after whitening it should be close to 0, which is what makes the
    SimHash bit-collision probability ``1 - theta / pi`` behave like 0.5 for
    unrelated images.
    """
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("need a 2-D matrix with at least two rows")
    rng = np.random.default_rng(seed)
    count = min(int(samples), values.shape[0] * 2)
    left = rng.integers(0, values.shape[0], size=count)
    right = rng.integers(0, values.shape[0], size=count)
    keep = left != right
    left, right = left[keep], right[keep]
    if left.size == 0:
        raise ValueError("no distinct pairs could be sampled")
    normalized = l2_normalize(values)
    return float((normalized[left] * normalized[right]).sum(axis=1).mean())


if __name__ == "__main__":
    raise SystemExit(main())
