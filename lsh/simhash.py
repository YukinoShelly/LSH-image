"""SimHash (random-hyperplane LSH) for cosine similarity.

Reference implementation of handbook sections 6.2, 7.3 and 7.4. The layout is
frozen so the distributed version can be checked bit for bit against this one:

* the projection matrix ``W`` has shape ``(dim, bands * rows)`` and is drawn
  from ``numpy.random.default_rng(seed).standard_normal`` in one call, so the
  column order is reproducible;
* band ``b`` owns the columns ``[b * rows, (b + 1) * rows)``;
* inside a band, column ``j`` contributes the bit whose weight is ``1 << j``
  (handbook uses ``POW = 1 << arange(R)``);
* a band key packs the band index into the high bits, ``(b << rows) | code``,
  which keeps keys integers (handbook appendix B, item 1: string hashes are
  randomized per process).

Signatures are computed in ``float64`` on purpose. ``float32`` projections flip
bits near a hyperplane, which would blur the 0.01 error budget the collision
test is checked against; the Spark version may use ``float32`` to save memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import numpy as np

__all__ = [
    "SimHash",
    "derive_seed",
    "make_hyperplanes",
    "project",
    "projection_matrix",
    "sign_batch",
]

# (bands << rows) | code must stay inside a signed 64-bit integer.
_MAX_BANDS_TIMES_CODES = 2 ** 63


@lru_cache(maxsize=16)
def _cached_projection_matrix(dim: int, bands: int, rows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((dim, bands * rows))
    matrix.setflags(write=False)
    return matrix


@lru_cache(maxsize=16)
def _cached_bit_weights(rows: int) -> np.ndarray:
    weights = (1 << np.arange(rows, dtype=np.int64))
    weights.setflags(write=False)
    return weights


def projection_matrix(dim: int, bands: int, rows: int, seed: int) -> np.ndarray:
    """Return the read-only ``(dim, bands * rows)`` hyperplane matrix.

    Cached per ``(dim, bands, rows, seed)`` and never mutated, so every caller
    sharing the same parameters sees the same random planes.
    """
    if dim <= 0 or bands <= 0 or rows <= 0:
        raise ValueError("dim, bands and rows must be positive integers")
    return _cached_projection_matrix(dim, bands, rows, seed)


def derive_seed(*parts) -> int:
    """Derive a reproducible 64-bit seed from ``(config.seed, family, params...)``.

    Handbook 16.3 requires every random parameter to come from
    ``(config.seed, 族名, 参数)`` so that B and C reloading the same configuration
    get the same hyperplanes. Python's ``hash()`` must not be used here: it is
    salted per process (appendix B, item 1).
    """
    if not parts:
        raise ValueError("at least one part is required")
    token = "|".join(repr(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "big")


def make_hyperplanes(dim: int, bands: int, rows: int, seed: int) -> np.ndarray:
    """Contract A-1: the read-only ``(dim, bands * rows)`` hyperplane matrix."""
    if int(dim) <= 0:
        raise ValueError("dim must be positive")
    return projection_matrix(int(dim), int(bands), int(rows), int(seed))


def project(vectors, hyperplanes: np.ndarray) -> np.ndarray:
    """Contract A-1: ``X @ W``; the raw projections feed multi-probe lookups."""
    matrix = np.asarray(vectors, dtype=np.float64)
    single = matrix.ndim == 1
    if single:
        matrix = matrix[None, :]
    if matrix.ndim != 2:
        raise ValueError(f"vectors must be 1-D or 2-D, got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("vectors must be finite")
    weights = np.asarray(hyperplanes)
    if weights.ndim != 2 or weights.shape[0] != matrix.shape[1]:
        raise ValueError(
            f"hyperplane matrix must be ({matrix.shape[1]}, bands*rows), got {weights.shape}"
        )
    out = matrix @ weights
    return out[0] if single else out


def sign_batch(vectors, hyperplanes: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """Contract A-1: the ``(n, bands)`` int64 band code of every vector."""
    if int(bands) <= 0 or int(rows) <= 0:
        raise ValueError("bands and rows must be positive")
    if int(np.asarray(hyperplanes).shape[1]) != int(bands) * int(rows):
        raise ValueError("hyperplane width must equal bands * rows")
    projections = project(vectors, hyperplanes)
    if projections.ndim == 1:
        projections = projections[None, :]
    weights = (1 << np.arange(int(rows), dtype=np.int64))
    bits = (projections >= 0.0).reshape(-1, int(bands), int(rows))
    return (bits * weights).sum(axis=-1, dtype=np.int64)


@dataclass(frozen=True)
class SimHash:
    """Random-hyperplane LSH with the AND-OR banding of handbook section 6.1.

    ``bands * rows`` is the signature length, e.g. ``bands=32, rows=8`` gives
    the 256-bit signature used in the handbook parameter table.
    """

    dim: int
    bands: int = 32
    rows: int = 8
    seed: int = 0
    dtype: np.dtype = np.float64

    def __post_init__(self) -> None:
        for name in ("dim", "bands", "rows"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.bands * (1 << int(self.rows)) > _MAX_BANDS_TIMES_CODES:
            raise ValueError("bands * 2**rows overflows int64 band keys")
        if np.dtype(self.dtype) not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("dtype must be float32 or float64")

    # ---- geometry -----------------------------------------------------

    @property
    def signature_bits(self) -> int:
        """Length of the full signature, ``bands * rows``."""
        return int(self.bands) * int(self.rows)

    @property
    def weights(self) -> np.ndarray:
        """Bit weights ``[1, 2, 4, ...]`` inside one band (read-only)."""
        return _cached_bit_weights(int(self.rows))

    @property
    def matrix(self) -> np.ndarray:
        """The shared read-only hyperplane matrix."""
        return projection_matrix(int(self.dim), int(self.bands), int(self.rows), int(self.seed))

    # ---- vector handling ----------------------------------------------

    def _as_matrix(self, vectors) -> np.ndarray:
        matrix = np.asarray(vectors, dtype=self.dtype)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(
                f"expected vectors with {self.dim} components, got shape {matrix.shape}"
            )
        if matrix.shape[0] == 0:
            raise ValueError("at least one vector is required")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("vectors must be finite")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.all(norms > 0):
            raise ValueError("the cosine of a zero vector is undefined")
        return matrix

    # ---- signatures ----------------------------------------------------

    def bits(self, vectors) -> np.ndarray:
        """Return the raw bits as a ``(n, bands * rows)`` boolean array."""
        return project(self._as_matrix(vectors), self.matrix) >= 0.0

    def band_codes(self, vectors) -> np.ndarray:
        """Return the ``(n, bands)`` integer code of every band."""
        return sign_batch(self._as_matrix(vectors), self.matrix, int(self.bands), int(self.rows))

    def band_keys(self, vectors) -> np.ndarray:
        """Return the ``(n, bands)`` band keys ``(b << rows) | code``."""
        from .banding import band_keys as _band_keys

        return _band_keys(self.band_codes(vectors), int(self.rows))

    def signature(self, vector) -> np.ndarray:
        """Return the ``(bands,)`` code array of a single vector."""
        return self.band_codes(vector)[0]

    def full_signature(self, vector) -> int:
        """Return the whole ``bands * rows``-bit signature as one integer."""
        signature = 0
        for code in self.signature(vector)[::-1]:
            signature = (signature << int(self.rows)) | int(code)
        return signature

    def bit_agreement(self, left, right) -> float:
        """Fraction of equal signature bits between two aligned batches.

        This is the sample estimate of ``1 - theta / pi`` from handbook 6.2.
        """
        left_bits = self.bits(left)
        right_bits = self.bits(right)
        if left_bits.shape != right_bits.shape:
            raise ValueError("both arguments must contain the same number of vectors")
        return float((left_bits == right_bits).mean())

    def probe_keys(self, vector, probes: int = 1) -> list[int]:
        """Return the query-side probe keys for one vector (handbook 7.4).

        Delegates to :func:`lsh.multiprobe.probe_keys`, which is the A-2 contract.
        """
        from .multiprobe import probe_keys as _probe_keys

        matrix = self._as_matrix(vector)
        if matrix.shape[0] != 1:
            raise ValueError("probe_keys expects exactly one vector")
        return _probe_keys(
            project(matrix, self.matrix)[0], int(self.bands), int(self.rows), probes
        )
