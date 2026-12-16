"""Deep global feature extraction -- task C-3 of the v3.0 handbook.

Contract (C-3 + 16.2):

* input: the packed image shards (``data/parquet/<dataset>/part-*.parquet``);
* output: ``features/raw_<model>_<tier>.parquet`` with columns ``id:int64`` and
  ``vec:array<float32>``, plus ``meta.json`` in the same directory recording the
  model name, **weight version** and preprocessing parameters;
* the three candidates of 6.1 are supported: DINOv2 ViT-S/14, ResNet-50 + GeM,
  CLIP ViT-B/32;
* the **single-process and Spark versions must share one preprocessing and
  inference function** and agree to 1e-4 -- that is the acceptance line, and the
  reason :func:`encode_images` is shared with the online query path;
* multi-scale (6.3) and the query-side 4-orientation option are supported.

Two environment facts this module works around, both documented in
``docs/项目现状与待实现功能.md``: ``torch.hub`` cannot download the DINOv2 repo on
this network (a local clone is used instead), and Hugging Face is only reachable
through the mirror for the CLIP weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
import argparse
import io
import json
import os
import sys
import time
from typing import Callable, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torchvision
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BASE_SIZE = 224
MODELS = ("resnet50", "dinov2", "clip")
PATCH_MULTIPLE = {"dinov2": 14, "resnet50": 1, "clip": 1}
DINOV2_REPO = Path(os.environ.get("DINOV2_REPO", Path.home() / "models" / "dinov2"))
SCHEMA = pa.schema([("id", pa.int64()), ("vec", pa.list_(pa.float32()))])


class GeM(nn.Module):
    """Generalized mean pooling ``(mean(x**p))**(1/p)`` over the spatial dims."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = float(p)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(min=self.eps).pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)

    def extra_repr(self) -> str:
        return f"p={self.p}, eps={self.eps}"


@dataclass(frozen=True)
class ModelSpec:
    """Everything needed to reproduce a feature run."""

    name: str
    dim: int
    weight_version: str
    encode: Callable[[torch.Tensor], torch.Tensor]
    transform_for_size: Callable[[int], Callable]
    preprocess: str
    pooling: str | None = None


def _image_transform(size: int):
    """Short side to ``size + 32``, centre crop ``size``, ImageNet normalization."""
    return torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(size + 32),
            torchvision.transforms.CenterCrop(size),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_model(name: str) -> ModelSpec:
    """Load one of the three candidates and describe it for ``meta.json``."""
    if name == "test":
        # A trivial, weight-free model used by tests/test_extract.py to check that
        # the single-process and Spark paths really share one code path. It never
        # appears in MODELS, so it cannot be selected from the CLI accidentally.
        def encode(batch: torch.Tensor) -> torch.Tensor:
            flat = batch.flatten(2)
            return torch.cat([flat.mean(dim=2), flat.std(dim=2)], dim=1)

        return ModelSpec(
            name="test",
            dim=6,
            weight_version="none (unit-test model)",
            encode=encode,
            transform_for_size=_image_transform,
            preprocess="short-side size+32 resize, center crop, ImageNet normalization",
        )

    if name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.avgpool = GeM()
        model.fc = nn.Identity()
        model.eval()
        return ModelSpec(
            name="resnet50",
            dim=2048,
            weight_version=str(weights),
            encode=model,
            transform_for_size=_image_transform,
            preprocess="short-side size+32 resize, center crop, ImageNet normalization",
            pooling="gem(p=3)",
        )

    if name == "dinov2":
        if not DINOV2_REPO.is_dir():
            raise SystemExit(
                f"DINOv2 本地仓库不存在: {DINOV2_REPO}\n"
                '  curl -sL -o /tmp/dinov2.zip '
                "https://codeload.github.com/facebookresearch/dinov2/zip/refs/heads/main\n"
                f"  unzip -q /tmp/dinov2.zip -d /tmp && mv /tmp/dinov2-main {DINOV2_REPO}"
            )
        model = torch.hub.load(
            str(DINOV2_REPO), "dinov2_vits14", source="local", pretrained=True, verbose=False
        )
        model.eval()
        return ModelSpec(
            name="dinov2",
            dim=384,
            weight_version="dinov2_vits14_pretrain (local clone)",
            encode=model,
            transform_for_size=_image_transform,
            preprocess="short-side size+32 resize, center crop (multiple of 14), ImageNet normalization",
            pooling=None,
        )

    if name == "clip":
        # huggingface.co is unreachable here; the mirror serves identical weights.
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model.eval()
        return ModelSpec(
            name="clip",
            dim=512,
            weight_version="openai ViT-B-32 (open_clip)",
            encode=model.encode_image,
            transform_for_size=lambda size: preprocess,
            preprocess="open_clip ViT-B-32 eval transform",
            pooling=None,
        )

    raise SystemExit(f"unknown model {name!r}; choose from {', '.join(MODELS)}")


def scale_sizes(model_name: str, scales: Sequence[float]) -> list[int]:
    """Resolve scale factors to pixel sizes, honouring the ViT patch multiple."""
    multiple = PATCH_MULTIPLE.get(model_name, 1)
    sizes = []
    for scale in scales:
        size = int(round(BASE_SIZE * float(scale) / multiple)) * multiple
        sizes.append(max(multiple, size))
    return sizes


def _to_image(blob: bytes) -> Image.Image:
    return Image.open(io.BytesIO(blob)).convert("RGB")


def _ship_package_zip() -> Path:
    """Zip this package so Spark executors can ``import features.extract``."""
    import tempfile
    import zipfile

    project_root = Path(__file__).resolve().parents[1]
    archive = Path(tempfile.gettempdir()) / "lsh_image_features.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted((project_root / "features").rglob("*.py")):
            bundle.write(path, arcname=str(path.relative_to(project_root)))
    return archive


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise ValueError("a feature vector has zero norm")
    return (matrix / norms).astype(np.float32, copy=False)


def extract_rows(
    rows: Iterable[tuple[int, bytes]],
    spec: ModelSpec,
    sizes: Sequence[int],
    batch_size: int = 32,
    threads: int = 1,
) -> list[tuple[int, np.ndarray]]:
    """Decode a packed partition and use the same encoder as online queries."""
    torch.set_num_threads(max(1, int(threads)))
    items = list(rows)
    if not items:
        return []
    ids = [int(image_id) for image_id, _ in items]
    images = [_to_image(blob) for _, blob in items]
    return list(zip(ids, encode_images(images, spec, sizes, batch_size)))


def encode_images(images: Sequence[Image.Image], spec: ModelSpec, sizes: Sequence[int],
                  batch_size: int = 32) -> np.ndarray:
    """Encode oriented RGB images, averaging across scales before L2 normalization."""
    if not images or not sizes or batch_size < 1:
        raise ValueError("expected images, crop sizes and a positive batch size")
    accumulated: np.ndarray | None = None
    for size in sizes:
        transform = spec.transform_for_size(int(size))
        tensors = [transform(image) for image in images]
        scale_outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[start:start + batch_size])
                scale_outputs.append(
                    spec.encode(batch).detach().to(torch.float32).cpu().numpy()
                )
        scale_matrix = np.concatenate(scale_outputs).astype(np.float32)
        accumulated = scale_matrix if accumulated is None else accumulated + scale_matrix

    matrix = _normalize_rows(accumulated / float(len(sizes)))
    if matrix.shape[1] != spec.dim:
        raise ValueError(f"{spec.name} produced {matrix.shape[1]} dims, expected {spec.dim}")
    return matrix


def encode_orientations(images, spec, sizes, batch_size=32):
    """Keep four query vectors separate, for a max over gallery similarities."""
    rotations = (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                 Image.Transpose.ROTATE_270)
    views = [image if op is None else image.transpose(op) for image in images for op in rotations]
    return encode_images(views, spec, sizes, batch_size).reshape(len(images), 4, spec.dim)


def _read_shard(shard: Path) -> list[tuple[int, bytes]]:
    table = pq.read_table(shard, columns=["id", "bytes"])
    return list(zip(table.column("id").to_pylist(), table.column("bytes").to_pylist()))


def extract_single_process(
    parquet_dirs: Sequence[Path],
    spec: ModelSpec,
    sizes: Sequence[int],
    batch_size: int = 32,
    threads: int = 8,
    limit: int | None = None,
    progress: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference path: one process, same :func:`extract_rows` as the cluster."""
    ids: list[int] = []
    chunks: list[np.ndarray] = []
    started = time.time()
    for directory in parquet_dirs:
        for shard in sorted(Path(directory).glob("part-*.parquet")):
            rows = _read_shard(shard)
            if limit is not None:
                rows = rows[: max(0, limit - len(ids))]
            for start in range(0, len(rows), batch_size):
                chunk = rows[start:start + batch_size]
                for image_id, vector in extract_rows(chunk, spec, sizes, batch_size, threads):
                    ids.append(image_id)
                    chunks.append(vector)
                if progress and len(ids) % 2_000 < batch_size:
                    rate = len(ids) / max(time.time() - started, 1e-9)
                    print(f"  ... {len(ids)} 张（{rate:.1f} 张/秒）", flush=True)
            if limit is not None and len(ids) >= limit:
                break
        if limit is not None and len(ids) >= limit:
            break
    if not ids:
        raise SystemExit("no images were read")
    return np.asarray(ids, dtype=np.int64), np.stack(chunks)


def _start_worker(model_name, sizes, batch_size, threads):
    # Spawn avoids inheriting PyTorch's active thread pool. Each worker owns its model.
    global _worker_args
    torch.set_num_threads(threads)
    _worker_args = (build_model(model_name), sizes, batch_size, threads)


def _encode_batch(rows):
    return extract_rows(rows, *_worker_args)


def extract_local_pool(parquet_dirs, model_name, sizes, workers, batch_size=32,
                       threads_per_task=1, limit=None):
    """Stream bounded record batches to independent CPU workers, preserving ID order."""
    def batches():
        remaining = limit
        for directory in parquet_dirs:
            for shard in sorted(Path(directory).glob("part-*.parquet")):
                for batch in pq.ParquetFile(shard).iter_batches(batch_size=batch_size, columns=["id", "bytes"]):
                    if remaining is not None:
                        if remaining <= 0:
                            return
                        batch = batch.slice(0, remaining)
                        remaining -= batch.num_rows
                    yield list(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()))

    args = (model_name, sizes, batch_size, threads_per_task)
    with get_context("spawn").Pool(workers, initializer=_start_worker, initargs=args) as pool:
        records = [pair for batch in pool.imap(_encode_batch, batches()) for pair in batch]
    if not records:
        raise ValueError("no images were read")
    ids, vectors = zip(*records)
    return np.asarray(ids, dtype=np.int64), np.stack(vectors)


def extract_spark(
    parquet_dirs: Sequence[Path],
    spec: ModelSpec,
    sizes: Sequence[int],
    master: str = "local[8]",
    batch_size: int = 32,
    partitions: int = 8,
    threads_per_task: int = 1,
    limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Distributed path: ``mapPartitions`` with the same :func:`extract_rows`."""
    from pyspark import SparkConf, SparkContext

    # Executors must run this interpreter, otherwise they fall back to the system
    # python, which has numpy but not torch/Pillow/pyarrow. The environment
    # variable is what PySpark actually honours (verified on 3.5).
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    conf = SparkConf().setMaster(master).setAppName(f"extract-{spec.name}")
    conf.set("spark.ui.enabled", "false")
    conf.set("spark.executorEnv.PYTHONHASHSEED", "0")
    context = SparkContext(conf=conf)
    context.setLogLevel("ERROR")
    # Executors have no repository on sys.path; ship the package so that
    # build_model() can be called inside the partition (handbook note in
    # docs/项目现状与待实现功能.md).
    context.addPyFile(str(_ship_package_zip()))

    # The model object is not picklable; executors rebuild it from the name.
    model_name = spec.name
    rows: list[tuple[int, bytes]] = []
    for directory in parquet_dirs:
        for shard in sorted(Path(directory).glob("part-*.parquet")):
            rows.extend(_read_shard(shard))
            if limit is not None and len(rows) >= limit:
                break
        if limit is not None and len(rows) >= limit:
            break
    rows = rows[:limit] if limit is not None else rows

    def encode_partition(items):
        local_spec = build_model(model_name)
        items = iter(items)
        while chunk := list(islice(items, batch_size)):
            yield from extract_rows(chunk, local_spec, sizes, batch_size, threads_per_task)

    try:
        rdd = context.parallelize(rows, max(1, int(partitions)))
        collected = rdd.mapPartitions(encode_partition).collect()
    finally:
        context.stop()

    collected.sort(key=lambda item: item[0])
    ids = np.asarray([image_id for image_id, _ in collected], dtype=np.int64)
    matrix = np.stack([vector for _, vector in collected])
    return ids, matrix


def save_raw_parquet(output: Path, ids: np.ndarray, matrix: np.ndarray) -> dict:
    """Write ``features/raw_<model>_<tier>.parquet`` (contract 16.2)."""
    table = pa.Table.from_pylist(
        [{"id": int(image_id), "vec": vector.tolist()}
         for image_id, vector in zip(ids, matrix)],
        schema=SCHEMA,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd")
    return {"output": str(output), "rows": table.num_rows, "bytes": output.stat().st_size}


def save_meta(output_dir: Path, spec: ModelSpec, tier: str, sizes: Sequence[int],
              elapsed: float, extra: dict | None = None) -> Path:
    """Write the ``meta.json`` that C-3 requires next to the features."""
    meta = {
        "model": spec.name,
        "dim": spec.dim,
        "weight_version": spec.weight_version,
        "preprocess": spec.preprocess,
        "pooling": spec.pooling,
        "tier": tier,
        "crop_sizes": list(int(size) for size in sizes),
        "l2_normalized": True,
        "dtype": "float32",
        "elapsed_seconds": round(elapsed, 1),
        "schema": ["id", "vec"],
    }
    if extra:
        meta.update(extra)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "meta.json"
    existing = []
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = []
    entries = existing if isinstance(existing, list) else [existing]
    entries = [entry for entry in entries
               if not (entry.get("model") == spec.name and entry.get("tier") == tier)]
    entries.append(meta)
    target.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="提取深度全局特征（契约 C-3）")
    parser.add_argument("--parquet", type=Path, nargs="+", required=True,
                        help="打包后的图像分片目录（可多个）")
    parser.add_argument("--out", type=Path, required=True, help="features/ 目录")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--tier", default="S")
    parser.add_argument("--scales", default="1.0", help="逗号分隔，如 1.0,0.707,1.414")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1, help="单机进程数，每个进程使用 --threads-per-task 个线程")
    parser.add_argument("--spark", default=None,
                        help="给了 master（如 local[8] 或 spark://127.0.0.1:7077）就走分布式")
    parser.add_argument("--partitions", type=int, default=8)
    parser.add_argument("--threads-per-task", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    scales = [float(value) for value in args.scales.split(",") if value.strip()]
    if not scales or any(not np.isfinite(scale) or scale <= 0 for scale in scales):
        parser.error("--scales must contain positive finite factors")
    if min(args.workers, args.threads, args.threads_per_task, args.batch_size) < 1:
        parser.error("thread, worker and batch sizes must be positive")
    if args.spark and args.workers != 1:
        parser.error("--workers is only for local extraction")
    started = time.time()
    spec = build_model(args.model)
    sizes = scale_sizes(args.model, scales)
    print(f"=== {args.model}（{spec.dim} 维，权重 {spec.weight_version}）===")
    print(f"  裁剪尺寸: {sizes}")

    if args.spark:
        print(f"  分布式提取: master={args.spark}, partitions={args.partitions}")
        ids, matrix = extract_spark(
            args.parquet, spec, sizes,
            master=args.spark,
            batch_size=args.batch_size,
            partitions=args.partitions,
            threads_per_task=args.threads_per_task,
            limit=args.limit,
        )
    elif args.workers > 1:
        ids, matrix = extract_local_pool(args.parquet, args.model, sizes, args.workers,
                                         args.batch_size, args.threads_per_task, args.limit)
    else:
        ids, matrix = extract_single_process(
            args.parquet, spec, sizes,
            batch_size=args.batch_size, threads=args.threads, limit=args.limit,
        )

    order = np.argsort(ids, kind="stable")
    ids, matrix = ids[order], matrix[order]
    if len(set(int(value) for value in ids)) != len(ids):
        raise SystemExit("duplicate ids in the extracted features")

    tier = args.tier.lower()
    output = args.out / f"raw_{args.model}_{tier}.parquet"
    info = save_raw_parquet(output, ids, matrix)
    elapsed = time.time() - started
    save_meta(args.out, spec, tier, sizes, elapsed,
              extra={"rows": len(ids), "ids_sorted": True})

    print(f"=== 完成: {info['rows']} 行 × {matrix.shape[1]} 维, "
          f"{info['bytes'] / 1e6:.1f} MB, {elapsed / 60:.1f} 分钟 ===")
    print(f"  {info['output']}")
    print(f"  {args.out / 'meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
