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
import numpy as np

__all__ = ["SimHash", "projection_matrix"]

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
        projections = self._as_matrix(vectors) @ self.matrix
        return projections >= 0.0

    def band_codes(self, vectors) -> np.ndarray:
        """Return the ``(n, bands)`` integer code of every band."""
        bits = self.bits(vectors).reshape(-1, int(self.bands), int(self.rows))
        return (bits * self.weights).sum(axis=-1)

    def band_keys(self, vectors) -> np.ndarray:
        """Return the ``(n, bands)`` band keys ``(b << rows) | code``."""
        codes = self.band_codes(vectors)
        band_ids = np.arange(int(self.bands), dtype=np.int64) << int(self.rows)
        return band_ids | codes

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

        Each band contributes its own key plus one key per probe, obtained by
        flipping the ``probes`` bits whose projection is closest to the
        hyperplane, i.e. the bits most likely to flip for a near neighbour.
        """
        if not isinstance(probes, (int, np.integer)) or isinstance(probes, bool):
            raise TypeError("probes must be an integer")
        if not 0 <= probes <= int(self.rows):
            raise ValueError(f"probes must be between 0 and {self.rows}")
        matrix = self._as_matrix(vector)
        if matrix.shape[0] != 1:
            raise ValueError("probe_keys expects exactly one vector")
        projections = (matrix @ self.matrix).reshape(int(self.bands), int(self.rows))
        keys: list[int] = []
        for band in range(int(self.bands)):
            band_projection = projections[band]
            code = int(((band_projection >= 0.0) * self.weights).sum())
            base = (band << int(self.rows)) | code
            keys.append(base)
            for bit in np.argsort(np.abs(band_projection), kind="stable")[:probes]:
                keys.append(base ^ (1 << int(bit)))
        return keys
