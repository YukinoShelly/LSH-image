"""Banding keys -- task A-2 of the v3.0 handbook.

The contract (16.3, A-2) is:

    band_keys(codes, R) -> list[int]        key = (b << R) | code

Band *b* owns the low ``R`` bits of the key and the band index sits in the high
bits, so every ``(band, code)`` pair maps to a unique integer. That matters for
two reasons the handbook calls out:

* the key stays an **integer**, so it is stable across processes regardless of
  ``PYTHONHASHSEED`` (appendix B, item 1);
* Spark can range-partition on it, which is what makes the co-partitioned join
  in ``pipeline/query_batch.py`` cheap.

MinHash signatures have the same shape (``B`` bands of ``R`` hashes each) but
the band value is a *tuple*, not a packed code. :func:`minhash_band_keys` folds
``(b, tuple(...))`` into a deterministic integer with Horner's rule instead of
Python's ``hash()``, for the same reason.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MINHASH_BAND_BASE", "band_keys", "minhash_band_keys"]

# Base for folding a MinHash band tuple. 2**31 keeps every intermediate product
# inside a signed 64-bit integer while staying well above any single hash value.
MINHASH_BAND_BASE = 1 << 31


def _check_rows(rows: int) -> int:
    if not isinstance(rows, (int, np.integer)) or isinstance(rows, bool):
        raise TypeError("R must be an integer")
    if int(rows) <= 0:
        raise ValueError(f"R must be positive, got {rows}")
    if int(rows) >= 62:
        raise ValueError("R must be < 62 so (b << R) | code fits in int64")
    return int(rows)


def band_keys(codes, rows: int):
    """Return the band keys of one vector (1-D) or a batch (2-D).

    ``codes`` holds one integer code per band, each in ``[0, 2**rows)``. A 1-D
    input returns a ``list[int]`` as the contract asks; a 2-D input returns an
    ``int64`` array of shape ``(n, bands)`` so the Spark stage can stay vectorised.
    """
    rows = _check_rows(rows)
    array = np.asarray(codes)
    if array.ndim == 1:
        single = True
        array = array[None, :]
    elif array.ndim == 2:
        single = False
    else:
        raise ValueError(f"codes must be 1-D or 2-D, got shape {array.shape}")
    if array.shape[1] == 0:
        raise ValueError("at least one band is required")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"band codes must be integers, got {array.dtype}")
    limit = 1 << rows
    if int(array.min()) < 0 or int(array.max()) >= limit:
        raise ValueError(f"band codes must lie in [0, {limit})")
    band_ids = np.arange(array.shape[1], dtype=np.int64) << rows
    keys = band_ids | array.astype(np.int64)
    return keys[0].tolist() if single else keys


def minhash_band_keys(signature, rows: int) -> list[int]:
    """Fold MinHash band tuples into deterministic integers.

    ``signature`` has ``bands * rows`` entries; band ``b`` is the slice
    ``signature[b*rows : (b+1)*rows]``. The fold is a plain Horner evaluation
    modulo 2**63, which is reproducible on any platform and matches what the
    handbook asks for ("``(b, tuple(...))`` 再映射为确定性整数").
    """
    rows = _check_rows(rows)
    values = np.asarray(signature).ravel()
    if values.size == 0:
        raise ValueError("signature is empty")
    if values.size % rows:
        raise ValueError(f"signature length {values.size} is not a multiple of R={rows}")
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"signature must be integers, got {values.dtype}")
    if int(values.min()) < 0:
        raise ValueError("signature values must be non-negative")

    modulus = 1 << 63
    keys: list[int] = []
    for band in range(values.size // rows):
        accumulator = band
        for value in values[band * rows:(band + 1) * rows]:
            accumulator = (accumulator * MINHASH_BAND_BASE + int(value)) % modulus
        keys.append(accumulator)
    return keys
