"""Bit-sampling LSH and multi-index hashing (MIH) for 64-bit perceptual hashes.

Handbook section 6.4. Two different ideas serve two different purposes:

* **Bit sampling** is a probabilistic LSH family for the Hamming distance: bit
  ``i`` is a hash function, and two codes agree on it with probability
  ``1 - d_H / 64``. It plugs into the same banding machinery as SimHash, which
  makes it the right baseline for the "exact vs approximate" comparison.
* **Multi-index hashing** gives an *exact* guarantee for short distances. Split
  the 64-bit code into ``segments`` contiguous chunks: if ``d_H <= segments - 1``
  the pigeonhole principle forces at least one chunk to be identical, so
  looking up every chunk never misses such a pair. The handbook uses
  ``segments = 8`` (8 chunks of 8 bits), hence a guaranteed radius of 7.

Bucket keys are packed integers ``(segment << segment_bits) | value`` -- never
strings -- so the key is stable across processes regardless of
``PYTHONHASHSEED`` (handbook appendix B, item 1). The trade-off to report:
with 64 bits a random pair collides on one 8-bit segment with probability
1/256, so the candidate set grows quickly once the library reaches 10^6 codes.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BITS",
    "DEFAULT_SEGMENTS",
    "bit_sample_keys",
    "bit_sampling_collision",
    "bucket_keys",
    "hamming",
    "hamming_distance",
    "join_code",
    "max_exact_distance",
    "mih_keys",
    "split_code",
]

BITS = 64
DEFAULT_SEGMENTS = 8


def _check_bits(bits: int) -> int:
    if not isinstance(bits, (int, np.integer)) or isinstance(bits, bool):
        raise TypeError("bits must be an integer")
    if bits <= 0:
        raise ValueError(f"bits must be positive, got {bits}")
    return int(bits)


def _check_segments(segments: int, bits: int) -> int:
    if not isinstance(segments, (int, np.integer)) or isinstance(segments, bool):
        raise TypeError("segments must be an integer")
    segments = int(segments)
    if segments <= 0:
        raise ValueError(f"segments must be positive, got {segments}")
    if bits % segments:
        raise ValueError(f"{bits} bits cannot be split into {segments} equal segments")
    return segments


def _check_code(code: int, bits: int) -> int:
    if not isinstance(code, (int, np.integer)) or isinstance(code, bool):
        raise TypeError("code must be an integer")
    code = int(code)
    if not 0 <= code < (1 << bits):
        raise ValueError(f"code must be in [0, 2**{bits}), got {code}")
    return code


def hamming_distance(left: int, right: int, bits: int = BITS) -> int:
    """Population count of the XOR, i.e. the Hamming distance of two codes."""
    bits = _check_bits(bits)
    return (_check_code(left, bits) ^ _check_code(right, bits)).bit_count()


def max_exact_distance(segments: int = DEFAULT_SEGMENTS, bits: int = BITS) -> int:
    """Largest distance the pigeonhole argument still guarantees, ``segments - 1``."""
    bits = _check_bits(bits)
    return _check_segments(segments, bits) - 1


def _segment_width(segments: int, bits: int) -> int:
    return _check_bits(bits) // _check_segments(segments, bits)


def split_code(code: int, segments: int = DEFAULT_SEGMENTS, bits: int = BITS) -> tuple[int, ...]:
    """Slice a code into ``segments`` contiguous chunks, least significant first."""
    bits = _check_bits(bits)
    segments = _check_segments(segments, bits)
    value = _check_code(code, bits)
    width = bits // segments
    return tuple((value >> (index * width)) & ((1 << width) - 1) for index in range(segments))


def join_code(pieces, segments: int = DEFAULT_SEGMENTS, bits: int = BITS) -> int:
    """Inverse of :func:`split_code`."""
    bits = _check_bits(bits)
    segments = _check_segments(segments, bits)
    values = tuple(pieces)
    if len(values) != segments:
        raise ValueError(f"expected {segments} segments, got {len(values)}")
    width = bits // segments
    code = 0
    for index, value in enumerate(values):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise TypeError("segment values must be integers")
        if not 0 <= int(value) < (1 << width):
            raise ValueError(f"segment {index} value {value} does not fit in {width} bits")
        code |= int(value) << (index * width)
    return code


def bucket_keys(code: int, segments: int = DEFAULT_SEGMENTS, bits: int = BITS) -> list[int]:
    """Return the ``segments`` packed bucket keys of one code.

    Two codes with ``d_H <= segments - 1`` always share at least one key, which
    is the whole point of multi-index hashing.
    """
    bits = _check_bits(bits)
    segments = _check_segments(segments, bits)
    width = bits // segments
    return [(index << width) | piece for index, piece in enumerate(split_code(code, segments, bits))]


def bit_sampling_collision(distance: int, bits: int = BITS) -> float:
    """``P[h_i(x) = h_i(y)] = 1 - d_H / bits`` for one sampled bit."""
    bits = _check_bits(bits)
    if not isinstance(distance, (int, np.integer)) or isinstance(distance, bool):
        raise TypeError("distance must be an integer")
    if not 0 <= int(distance) <= bits:
        raise ValueError(f"distance must be within [0, {bits}], got {distance}")
    return 1.0 - int(distance) / bits


# ---------------------------------------------------------------------------
# Contract names (handbook v3.0, task A-5)
# ---------------------------------------------------------------------------


def hamming(left: int, right: int, bits: int = BITS) -> int:
    """Contract A-5: population count of ``left ^ right``."""
    return hamming_distance(left, right, bits=bits)


def mih_keys(code: int, segments: int = DEFAULT_SEGMENTS, bits: int = BITS) -> list[int]:
    """Contract A-5: the ``segments`` multi-index bucket keys of one 64-bit hash."""
    return bucket_keys(code, segments=segments, bits=bits)


def bit_sample_keys(code: int, indices, bands: int, rows: int,
                    bits: int = BITS) -> list[int]:
    """Contract A-5: bit-sampling band keys for one hash.

    ``indices`` holds ``bands * rows`` bit positions; band ``b`` reads
    ``indices[b*rows : (b+1)*rows]`` and packs the sampled bits into one integer
    code, so the key is ``(b << rows) | code`` -- the same integer layout as
    SimHash, which is what lets the same banding/index code serve both families.

    Bit sampling is probabilistic (``P[collision] = 1 - d_H/bits``), unlike
    multi-index hashing, which is exact within ``segments - 1``. E7 compares the
    two, which is why both live here.
    """
    bits = _check_bits(bits)
    for name, value in (("bands", bands), ("rows", rows)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    value = _check_code(code, bits)
    positions = np.asarray(indices).ravel()
    if not np.issubdtype(positions.dtype, np.integer):
        raise TypeError("bit indices must be integers")
    if positions.size != int(bands) * int(rows):
        raise ValueError(
            f"expected {int(bands) * int(rows)} bit indices, got {positions.size}"
        )
    if int(positions.min()) < 0 or int(positions.max()) >= bits:
        raise ValueError(f"bit indices must lie in [0, {bits})")

    keys: list[int] = []
    for band in range(int(bands)):
        chunk = positions[band * int(rows):(band + 1) * int(rows)]
        # Shift with Python ints: `value` may exceed int64 (a 64-bit hash with the
        # top bit set), and shifting it by a numpy integer would overflow.
        code_band = 0
        for offset, position in enumerate(chunk):
            if (value >> int(position)) & 1:
                code_band |= 1 << offset
        keys.append((band << int(rows)) | code_band)
    return keys
