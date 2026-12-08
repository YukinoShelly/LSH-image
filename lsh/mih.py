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
    "bit_sampling_collision",
    "bucket_keys",
    "hamming_distance",
    "join_code",
    "max_exact_distance",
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
