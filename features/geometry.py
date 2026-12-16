"""Verify a candidate by mutually matched patches voting for a similarity transform."""
import numpy as np


def spatial_support(left, right):
    """Return the largest consistent set of matches on two normalized 16 x 16 grids.

    A complex scale and translation encode rotation, uniform scaling and shift.
    Only separated, high-confidence matches propose a transform. The verification
    step counts *all* reciprocal matches within 1.5 cells, each at most once.
    """
    if left.shape != right.shape or left.ndim != 2 or len(left) != 256:
        raise ValueError("expected two 16 x 16 descriptor grids")
    cosine = left @ right.T
    if not np.isfinite(cosine).all():
        raise ValueError("nonfinite patch descriptor")
    best = cosine.argmax(axis=1)
    quality = cosine[np.arange(len(best)), best]
    matches = np.flatnonzero((cosine.argmax(axis=0)[best] == np.arange(len(best))) & (quality >= .5))
    if len(matches) < 3:
        return 0
    matches = matches[np.argsort(-quality[matches], kind="stable")]
    grid = np.arange(256) % 16 + 1j * (np.arange(256) // 16)
    u, v = grid[matches], grid[best[matches]]
    a, b = np.triu_indices(min(18, len(matches)), 1)
    span = (np.abs(u[a]-u[b]) >= 3) & (np.abs(v[a]-v[b]) >= 3)
    a, b = a[span], b[span]
    if not len(a):
        return 0
    scale = (v[a]-v[b]) / (u[a]-u[b])
    shift = v[a] - scale * u[a]
    error = np.abs(scale[:, None] * u + shift[:, None] - v)
    return int((error <= 1.5).sum(axis=1).max())
