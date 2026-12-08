"""Extract deep global features for every packed image.

Handbook section 5.1 narrows the candidate features down to three and section
5.5 requires the extraction to run in batches per partition. This module is the
reference, single-process version; the Spark version will call the same model
builders inside ``mapPartitions``.

The three candidates, all L2-normalized so cosine equals a dot product:

===================  ======  ==============================================
model                dim     notes
===================  ======  ==============================================
``resnet50``         2048    ImageNet-V2 weights, fc removed, **GeM pooling**
                             (handbook 5.1 asks for ResNet-50 + GeM)
``dinov2``            384    DINOv2 ViT-S/14, loaded from a local clone
``clip``              512    CLIP ViT-B/32, ``model.encode_image``
===================  ======  ==============================================

Outputs, one set per model, written next to each other:

* ``features_<model>.npy`` - ``(N, dim)`` float32, L2-normalized
* ``ids.npy`` / ``groups.npy`` / ``is_query.npy`` - the matching keys, in the
  same row order (sorted by ``id``), so evaluation never has to join
* ``meta_<model>.json`` - model, dim, row count, parameters, elapsed seconds

Row order is the Parquet ``id`` order, which ``data_prep.pack_parquet`` assigns
deterministically, so re-running reproduces the same matrices.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torchvision
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CROP_SIZE = 224
MODELS = ("resnet50", "dinov2", "clip")
DINOV2_REPO = Path(os.environ.get("DINOV2_REPO", Path.home() / "models" / "dinov2"))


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


def _image_transform(size: int = CROP_SIZE):
    """Short side to ``size + 32``, center crop, ImageNet normalization."""
    return torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(size + 32),
            torchvision.transforms.CenterCrop(size),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_model(name: str):
    """Return ``(encode_fn, transform, dim)`` for one of :data:`MODELS`."""
    if name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.avgpool = GeM()
        model.fc = nn.Identity()
        model.eval()
        return model, _image_transform(), 2048

    if name == "dinov2":
        if not DINOV2_REPO.is_dir():
            raise SystemExit(
                f"DINOv2 本地仓库不存在: {DINOV2_REPO}\n"
                "  获取方式：\n"
                '    curl -sL -o /tmp/dinov2.zip '
                "https://codeload.github.com/facebookresearch/dinov2/zip/refs/heads/main\n"
                "    unzip -q /tmp/dinov2.zip -d /tmp && "
                f"mv /tmp/dinov2-main {DINOV2_REPO}"
            )
        model = torch.hub.load(
            str(DINOV2_REPO), "dinov2_vits14", source="local", pretrained=True, verbose=False
        )
        model.eval()
        return model, _image_transform(), 384

    if name == "clip":
        # huggingface.co is unreachable from this network; the mirror serves the
        # same weights. Set before importing open_clip so huggingface_hub picks it up.
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        model.eval()
        return model.encode_image, preprocess, 512

    raise SystemExit(f"unknown model {name!r}; choose from {', '.join(MODELS)}")


def _shard_rows(shard: Path, limit: int | None):
    table = pq.read_table(shard, columns=["id", "group", "is_query", "bytes"])
    ids = table.column("id").to_numpy()
    groups = table.column("group").to_numpy()
    is_query = np.array(table.column("is_query").to_pylist(), dtype=bool)
    blobs = table.column("bytes").to_pylist()
    if limit is not None:
        ids, groups, is_query, blobs = ids[:limit], groups[:limit], is_query[:limit], blobs[:limit]
    return ids, groups, is_query, blobs


def extract(
    parquet_dir: Path,
    out_dir: Path,
    model_name: str,
    batch_size: int = 32,
    threads: int = 8,
    limit: int | None = None,
) -> dict:
    torch.set_num_threads(int(threads))
    encode, transform, dim = build_model(model_name)
    shards = sorted(parquet_dir.glob("part-*.parquet"))
    if not shards:
        raise SystemExit(f"no Parquet shards under {parquet_dir}")

    features: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    all_queries: list[np.ndarray] = []
    started = time.time()
    done = 0

    for shard_index, shard in enumerate(shards):
        ids, groups, is_query, blobs = _shard_rows(shard, limit)
        for start in range(0, len(blobs), batch_size):
            chunk = blobs[start:start + batch_size]
            tensors = [
                transform(Image.open(BytesIO(blob)).convert("RGB")) for blob in chunk
            ]
            batch = torch.stack(tensors)
            with torch.inference_mode():
                output = encode(batch)
            features.append(output.detach().to(torch.float32).cpu().numpy())
            all_ids.append(ids[start:start + len(chunk)])
            all_groups.append(groups[start:start + len(chunk)])
            all_queries.append(is_query[start:start + len(chunk)])
            done += len(chunk)
            if done % 2_000 < batch_size:
                elapsed = time.time() - started
                rate = done / max(elapsed, 1e-9)
                print(
                    f"  {done} 张 | {rate:.1f} 张/秒 | {elapsed / 60:.1f} 分钟"
                    f" | 预计剩余 {(32098 - done) / max(rate, 1e-9) / 60:.0f} 分钟"
                    if limit is None
                    else f"  {done} 张 | {rate:.1f} 张/秒",
                    flush=True,
                )
        if limit is not None and done >= limit:
            break
        print(f"  分片 {shard_index + 1}/{len(shards)} 完成（累计 {done} 张）", flush=True)

    matrix = np.concatenate(features).astype(np.float32)
    ids = np.concatenate(all_ids)
    groups = np.concatenate(all_groups)
    is_query = np.concatenate(all_queries)

    order = np.argsort(ids, kind="stable")
    matrix, ids, groups, is_query = matrix[order], ids[order], groups[order], is_query[order]

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(norms > 0):
        raise SystemExit("a feature vector has zero norm; cannot L2-normalize")
    matrix /= norms

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"features_{model_name}.npy", matrix)
    np.save(out_dir / "ids.npy", ids)
    np.save(out_dir / "groups.npy", groups)
    np.save(out_dir / "is_query.npy", is_query)

    meta = {
        "model": model_name,
        "dim": int(matrix.shape[1]),
        "rows": int(matrix.shape[0]),
        "queries": int(is_query.sum()),
        "groups": int(len({int(g) for g in groups if g != -1})),
        "l2_normalized": True,
        "dtype": "float32",
        "crop_size": CROP_SIZE,
        "gem_p": 3.0 if model_name == "resnet50" else None,
        "threads": int(threads),
        "batch_size": int(batch_size),
        "elapsed_seconds": round(time.time() - started, 1),
        "parquet": str(parquet_dir),
    }
    (out_dir / f"meta_{model_name}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="提取深度全局特征")
    parser.add_argument("--parquet", type=Path, required=True, help="Parquet 分片目录")
    parser.add_argument("--out", type=Path, required=True, help="特征输出目录")
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 张（冒烟测试用）")
    args = parser.parse_args(argv)

    print(f"=== {args.model}: {args.parquet} -> {args.out} ===")
    meta = extract(
        args.parquet,
        args.out,
        args.model,
        batch_size=args.batch_size,
        threads=args.threads,
        limit=args.limit,
    )
    print(f"=== 完成: {meta['rows']} 行 × {meta['dim']} 维，"
          f"{meta['queries']} 个查询，耗时 {meta['elapsed_seconds'] / 60:.1f} 分钟 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
