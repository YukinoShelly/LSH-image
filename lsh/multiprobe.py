"""Multi-probe key generation -- task A-2 of the v3.0 handbook.

The contract (A-2) is:

    probe_keys(proj_row, B, R, m) -> list[int]

A band only matches when all ``R`` bits agree, so a near neighbour that differs
in a single bit is missed. Multi-probe trades query-side work for recall without
touching the index: for each band, flip the ``m`` bits whose projection is
closest to the hyperplane (``|w·x|`` smallest), because those are the bits most
likely to differ for a similar vector.

Cost accounting that the report has to make (handbook 7.2):

* adding bands multiplies the **index size and the Shuffle**, since every band
  produces one more key per image;
* adding probes multiplies only the **number of lookups per query**, from ``B``
  to ``B * (1 + m)``.

That asymmetry is why probes are the cheap way to buy recall, and why E2 sweeps
``m`` together with ``(b, r)``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["probe_keys"]


def probe_keys(projection, bands: int, rows: int, probes: int = 1) -> list[int]:
    """Return ``bands * (1 + probes)`` bucket keys for one projected vector.

    ``projection`` is the ``(bands * rows,)`` row ``X @ W`` produced by
    :func:`lsh.simhash.project`. The returned list holds each band's own key
    immediately followed by its ``probes`` flipped variants.
    """
    for name, value in (("bands", bands), ("rows", rows)):
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if not isinstance(probes, (int, np.integer)) or isinstance(probes, bool):
        raise TypeError("probes must be an integer")
    if not 0 <= int(probes) <= int(rows):
        raise ValueError(f"probes must be between 0 and rows={rows}")

    values = np.asarray(projection, dtype=np.float64).ravel()
    if values.size != int(bands) * int(rows):
        raise ValueError(
            f"expected {int(bands) * int(rows)} projections, got {values.size}"
        )
    weights = (1 << np.arange(int(rows), dtype=np.int64))
    matrix = values.reshape(int(bands), int(rows))

    keys: list[int] = []
    for band in range(int(bands)):
        band_projection = matrix[band]
        code = int(((band_projection >= 0.0) * weights).sum())
        base = (band << int(rows)) | code
        keys.append(base)
        for bit in np.argsort(np.abs(band_projection), kind="stable")[: int(probes)]:
            keys.append(base ^ (1 << int(bit)))
    return keys
