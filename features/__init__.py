"""Feature extraction layer.

Handbook section 10 splits the repository into a ``features/`` package for
feature extraction and a ``lsh/`` package for the hashing algorithms. Only the
hand-written pHash lives here today; the deep global features (DINOv2 /
ResNet-GeM / CLIP) need PyTorch and the packed Parquet data, which arrive with
the data tier.
"""

from .phash import (
    BITS,
    DEFAULT_HASH_SIZE,
    DEFAULT_HIGHFREQ_FACTOR,
    cosine_basis,
    dct2d,
    phash_bits,
    phash_from_bytes,
    phash_from_path,
    phash_int,
)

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
