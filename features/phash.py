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

import numpy as np
from PIL import Image

__all__ = [
    "BITS",
    "DEFAULT_HASH_SIZE",
    "DEFAULT_HIGHFREQ_FACTOR",
    "cosine_basis",
    "dct2d",
    "phash_bits",
    "phash_from_bytes",
    "phash_from_path",
    "phash_int",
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
