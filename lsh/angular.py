"""Fixed-radius SimHash lookup. Scans packed signatures, not the float gallery.

A code is admitted iff its Hamming distance is at most floor(0.45 * bits).
The threshold is independent of labels, k, gallery size and the number of hits.
This is a linear scan of compact codes, distinct from multi-probe AND/OR buckets.
"""
from __future__ import annotations

import numpy as np

from .simhash import project

_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


def _encode(matrix, planes):
    # Zero padding is identical in every code, including the query.
    data = np.packbits(project(matrix, planes) >= 0, axis=-1, bitorder="little")
    if data.shape[-1] % 8:
        data = np.pad(data, ((0, 0), (0, -data.shape[-1] % 8)))
    return np.ascontiguousarray(data).view(np.uint64)


def _distances(codes, query):
    delta = np.bitwise_xor(codes, query)
    if hasattr(np, "bitwise_count"):
        counts = np.bitwise_count(delta)
    else:  # NumPy 1.x
        counts = _POPCOUNT[delta.view(np.uint8)]
    return counts.sum(axis=1, dtype=np.uint32)


class AngularIndex:
    """Keep row positions aligned with the immutable exported feature matrix."""

    def __init__(self, vectors, planes):
        self.planes = np.asarray(planes)
        x = np.asarray(vectors)
        if (self.planes.ndim != 2 or x.ndim != 2 or x.shape[1] != self.planes.shape[0]
                or not x.shape[1] or not self.planes.shape[1] or not np.isfinite(self.planes).all()):
            raise ValueError("expected a finite (D, bits) projection and an (N, D) gallery")
        self.bits = self.planes.shape[1]
        self.radius = self.bits * 45 // 100
        self.codes = np.empty((len(x), (self.bits + 63) // 64), dtype=np.uint64)
        for start in range(0, len(x), 1024):
            self.codes[start:start+1024] = _encode(x[start:start+1024], self.planes)
        self.codes.setflags(write=False)

    def positions(self, vector):
        """Read all signatures. Return every matching row, including ties at the radius."""
        q = np.asarray(vector)
        if q.ndim != 1:
            raise ValueError("expected a single query vector")
        code = _encode(q[None, :], self.planes)[0]
        return np.flatnonzero(_distances(self.codes, code) <= self.radius)
