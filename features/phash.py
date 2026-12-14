"""Hand-written 64-bit perceptual hash (pHash).

Handbook sections 5.4 and 6.4: pHash is the near-duplicate feature, and the DCT
has to be hand-written. The only library calls here are image decoding and the
resize (Pillow); the 2-D DCT-II and the median threshold are ours.

The recipe deliberately mirrors ``imagehash.phash`` so the two can be compared
bit for bit -- that comparison is a hard gate in handbook section 10:

1. convert to grayscale and resize to ``hash_size * highfreq_factor`` = 32 px;
2. take the 2-D DCT-II of that 32x32 block;
3. keep the low-frequency ``hash_size x hash_size`` = 8x8 corner;
4. set bit ``(u, v)`` when the coefficient exceeds the median of that corner.

Only the *relative* size of the coefficients is used, so an unnormalized cosine
basis is enough -- any constant factor cancels in step 4.

Bit order is row-major with bit ``row * hash_size + col`` having weight
``1 << (row * hash_size + col)``, i.e. ``[0, 0]`` is bit 0 and ``[7, 7]`` is bit
63. The order is arbitrary but frozen, because the multi-index hash in
``lsh/mih.py`` slices these 64 bits into contiguous 8-bit segments.
"""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import time

import numpy as np
from PIL import Image

__all__ = [
    "BITS",
    "DEFAULT_HASH_SIZE",
    "DEFAULT_HIGHFREQ_FACTOR",
    "cosine_basis",
    "dct2d",
    "export_parquet",
    "from_int64",
    "phash64",
    "phash_bits",
    "phash_from_bytes",
    "phash_from_path",
    "phash_int",
    "to_int64",
]

DEFAULT_HASH_SIZE = 8
DEFAULT_HIGHFREQ_FACTOR = 4
BITS = DEFAULT_HASH_SIZE * DEFAULT_HASH_SIZE


@lru_cache(maxsize=4)
def cosine_basis(size: int) -> np.ndarray:
    """Return the read-only ``(size, size)`` DCT-II basis ``cos(pi(2x+1)u/2N)``."""
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool):
        raise TypeError("size must be an integer")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    axis = np.arange(int(size), dtype=np.float64)
    basis = np.cos(np.pi * (2.0 * axis[None, :] + 1.0) * axis[:, None] / (2.0 * int(size)))
    basis.setflags(write=False)
    return basis


def dct2d(block) -> np.ndarray:
    """Separable 2-D DCT-II of a square block, ``C @ block @ C.T``."""
    values = np.asarray(block, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D block, got shape {values.shape}")
    if values.shape[0] != values.shape[1]:
        raise ValueError(f"expected a square block, got shape {values.shape}")
    if values.size == 0:
        raise ValueError("the block is empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("the block must be finite")
    basis = cosine_basis(values.shape[0])
    return basis @ values @ basis.T


def _as_image(source) -> Image.Image:
    if not isinstance(source, Image.Image):
        raise TypeError(f"expected a PIL image, got {type(source).__name__}")
    return source


def phash_bits(
    image,
    hash_size: int = DEFAULT_HASH_SIZE,
    highfreq_factor: int = DEFAULT_HIGHFREQ_FACTOR,
) -> np.ndarray:
    """Return the ``(hash_size, hash_size)`` boolean pHash of a PIL image."""
    for name, value in (("hash_size", hash_size), ("highfreq_factor", highfreq_factor)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    side = int(hash_size) * int(highfreq_factor)
    gray = _as_image(image).convert("L").resize((side, side), Image.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    corner = dct2d(pixels)[: int(hash_size), : int(hash_size)]
    return corner > np.median(corner)


def phash_int(
    image,
    hash_size: int = DEFAULT_HASH_SIZE,
    highfreq_factor: int = DEFAULT_HIGHFREQ_FACTOR,
) -> int:
    """Return the pHash as one Python integer (row-major bit order)."""
    bits = phash_bits(image, hash_size=hash_size, highfreq_factor=highfreq_factor)
    packed = np.packbits(bits.ravel(), bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


def phash_from_path(path, **kwargs) -> int:
    """Decode an image file and return its pHash."""
    with Image.open(Path(path)) as image:
        return phash_int(image, **kwargs)


def phash_from_bytes(raw: bytes, **kwargs) -> int:
    """Decode encoded image bytes and return the pHash."""
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise TypeError("raw must be non-empty bytes")
    with Image.open(BytesIO(bytes(raw))) as image:
        return phash_int(image, **kwargs)


# ---------------------------------------------------------------------------
# Contract names and the C-4 deliverable
# ---------------------------------------------------------------------------


def phash64(image, hash_size: int = DEFAULT_HASH_SIZE,
            highfreq_factor: int = DEFAULT_HIGHFREQ_FACTOR) -> int:
    """Contract C-4: ``phash64(img) -> int`` (64 bits at the default hash size)."""
    return phash_int(image, hash_size=hash_size, highfreq_factor=highfreq_factor)


def to_int64(value: int) -> int:
    """Fit a 64-bit hash into the contract's ``int64`` column (two's complement).

    A pHash may use bit 63, which does not fit in a signed 64-bit integer, so it
    is stored as the equivalent negative value and read back with :func:`from_int64`.
    """
    if not 0 <= int(value) < (1 << 64):
        raise ValueError("a pHash must fit in 64 bits")
    return int(value) - (1 << 64) if int(value) >= (1 << 63) else int(value)


def from_int64(value: int) -> int:
    """Inverse of :func:`to_int64`: recover the unsigned 64-bit hash."""
    return int(value) & ((1 << 64) - 1)


def export_parquet(parquet_dirs, output: Path, limit: int | None = None) -> dict:
    """Write ``features/phash_<tier>.parquet`` with columns ``id`` and ``h64``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("id", pa.int64()), ("h64", pa.int64())])
    rows: list[dict] = []
    started = time.time()
    for directory in parquet_dirs:
        for shard in sorted(Path(directory).glob("part-*.parquet")):
            table = pq.read_table(shard, columns=["id", "bytes"])
            for image_id, blob in zip(table.column("id").to_pylist(),
                                      table.column("bytes").to_pylist()):
                rows.append({"id": int(image_id), "h64": to_int64(phash_from_bytes(blob))})
                if limit is not None and len(rows) >= limit:
                    break
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise SystemExit("no images to hash")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), output, compression="zstd")
    return {
        "output": str(output),
        "rows": len(rows),
        "bytes": output.stat().st_size,
        "dtype": "int64",
        "elapsed_seconds": round(time.time() - started, 1),
    }


def main(argv=None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="导出 pHash 为契约 C-4 的 Parquet")
    parser.add_argument("--parquet", type=Path, nargs="+", required=True,
                        help="打包后的图像分片目录（可多个，例如 holidays 与 caltech256）")
    parser.add_argument("--out", type=Path, required=True, help="输出文件，例如 features/phash_s.parquet")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    info = export_parquet(args.parquet, args.out, limit=args.limit)
    print(f"=== 完成: {info['rows']} 行, {info['bytes'] / 1e6:.1f} MB, "
          f"{info['elapsed_seconds']}s ===")
    print(f"  {info['output']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
