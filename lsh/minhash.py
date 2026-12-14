"""MinHash over the multiset expansion of a real-valued feature vector.

Reference implementation of handbook section 6.3. A feature vector becomes a
*set of integers* so Broder's MinHash applies:

1. make the vector non-negative by splitting each component into its positive
   and negative part, giving ``2 * dim`` non-negative weights (skip this step
   when the feature is already non-negative, e.g. ResNet-GeM);
2. quantize to ``c_j = round(Q * v_j / sum(v))`` integer copies with ``Q=1000``;
3. expand to the multiset ``S = {(j, t) : 1 <= t <= c_j}`` and encode each pair
   as ``e = j * (Q + 1) + t`` so equal elements compare with ``==``.

With that encoding ``|S(x) & S(y)| = sum min(c_x, c_y)`` and
``|S(x) | S(y)| = sum max(c_x, c_y)``, which is exactly the generalized
(weighted) Jaccard similarity -- not the cosine used by SimHash. Reporting both
is the point of the "two families, head to head" experiment.

The signature uses ``h_i(e) = (a_i * e + b_i) mod p`` with ``p = 2**31 - 1``,
``a_i`` in ``[1, p)`` and ``b_i`` in ``[0, p)`` (handbook appendix B, item 7:
keep ``a_i`` and the elements below ``2**31`` to avoid int64 overflow).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

__all__ = [
    "DEFAULT_QUANT",
    "PRIME",
    "MinHash",
    "counts",
    "generalized_jaccard",
    "make_coefficients",
    "minhash_signature",
    "multiset_elements",
    "to_multiset_counts",
]

PRIME = (1 << 31) - 1
DEFAULT_QUANT = 1000


@lru_cache(maxsize=16)
def _cached_coefficients(hashes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=hashes, dtype=np.int64)
    b = rng.integers(0, PRIME, size=hashes, dtype=np.int64)
    a.setflags(write=False)
    b.setflags(write=False)
    return a, b


def counts(vector, quant: int = DEFAULT_QUANT, split_sign: bool = True) -> np.ndarray:
    """Quantize one feature vector into non-negative integer multiplicities.

    ``split_sign=True`` doubles the dimension (positive and negative parts) so
    an arbitrary real vector becomes non-negative; handbook 6.3 step 1.
    """
    if quant <= 0:
        raise ValueError("quant must be positive")
    values = np.asarray(vector, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"expected a 1-D feature vector, got shape {values.shape}")
    if values.size == 0:
        raise ValueError("the feature vector is empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("features must be finite")
    if split_sign:
        weights = np.concatenate([np.clip(values, 0.0, None), np.clip(-values, 0.0, None)])
    else:
        if np.any(values < 0.0):
            raise ValueError("split_sign=False requires non-negative features")
        weights = values
    total = float(weights.sum())
    if not total > 0.0:
        raise ValueError("the feature vector has no mass to quantize")
    return np.rint(quant * weights / total).astype(np.int64)


def multiset_elements(multiplicities, quant: int = DEFAULT_QUANT) -> np.ndarray:
    """Expand multiplicities into the encoded multiset of handbook 6.3."""
    caps = np.asarray(multiplicities)
    if caps.ndim != 1:
        raise ValueError("multiplicities must be a 1-D array")
    if caps.size and not np.issubdtype(caps.dtype, np.integer):
        raise TypeError("multiplicities must be integers")
    if np.any(caps < 0):
        raise ValueError("multiplicities must be non-negative")
    caps = caps.astype(np.int64, copy=False)
    present = np.nonzero(caps)[0]
    sizes = caps[present]
    total = int(sizes.sum())
    if total == 0:
        raise ValueError("the multiset is empty")
    stride = int(quant) + 1
    starts = np.repeat(present.astype(np.int64) * stride, sizes)
    # 1..c for every column, concatenated
    offsets = np.arange(1, total + 1, dtype=np.int64) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    return starts + offsets


@dataclass(frozen=True)
class MinHash:
    """MinHash signature over the generalized Jaccard similarity."""

    hashes: int = 128
    seed: int = 0
    quant: int = DEFAULT_QUANT
    split_sign: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.hashes, (int, np.integer)) or isinstance(self.hashes, bool):
            raise TypeError("hashes must be an integer")
        if self.hashes <= 0:
            raise ValueError("hashes must be positive")
        if not isinstance(self.seed, (int, np.integer)) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer")
        if self.quant <= 0:
            raise ValueError("quant must be positive")
        if not isinstance(self.split_sign, bool):
            raise TypeError("split_sign must be a bool")

    @property
    def coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Read-only ``(a, b)`` coefficient arrays shared per ``(hashes, seed)``."""
        return _cached_coefficients(int(self.hashes), int(self.seed))

    def counts(self, vector) -> np.ndarray:
        """Quantized multiplicities of one feature vector."""
        return counts(vector, quant=int(self.quant), split_sign=self.split_sign)

    def elements(self, vector) -> np.ndarray:
        """Encoded multiset of one feature vector."""
        return multiset_elements(self.counts(vector), quant=int(self.quant))

    def signature_of_elements(self, elements) -> np.ndarray:
        """MinHash signature of an already encoded multiset."""
        encoded = np.asarray(elements, dtype=np.int64).ravel()
        if encoded.size == 0:
            raise ValueError("cannot sign an empty multiset")
        if encoded.min() < 0:
            raise ValueError("encoded elements must be non-negative")
        if encoded.max() >= (1 << 31):
            raise ValueError("encoded elements must stay below 2**31")
        a, b = self.coefficients
        hashed = (a[:, None] * encoded[None, :] + b[:, None]) % PRIME
        return hashed.min(axis=1)

    def signature(self, vector) -> np.ndarray:
        """MinHash signature of one feature vector."""
        return self.signature_of_elements(self.elements(vector))

    @staticmethod
    def estimate(left, right) -> float:
        """Estimated Jaccard similarity ``J_hat = (1/k) * sum 1[sig equal]``."""
        left_signature = np.asarray(left)
        right_signature = np.asarray(right)
        if left_signature.shape != right_signature.shape:
            raise ValueError("signatures must have the same length")
        if left_signature.ndim != 1 or left_signature.size == 0:
            raise ValueError("signatures must be non-empty 1-D arrays")
        return float((left_signature == right_signature).mean())

    def jaccard(self, left, right) -> float:
        """Exact generalized Jaccard ``sum min / sum max`` (brute force)."""
        left_counts = self.counts(left)
        right_counts = self.counts(right)
        if left_counts.shape != right_counts.shape:
            raise ValueError("both vectors must have the same dimension")
        union = float(np.maximum(left_counts, right_counts).sum())
        if union == 0.0:
            raise ValueError("both multisets are empty")
        return float(np.minimum(left_counts, right_counts).sum()) / union


# ---------------------------------------------------------------------------
# Contract names (handbook v3.0, task A-4)
# ---------------------------------------------------------------------------


def to_multiset_counts(vector, quant: int = DEFAULT_QUANT, split_sign: bool = True) -> np.ndarray:
    """Contract A-4: quantized multiplicities ``c_j`` of one feature vector."""
    return counts(vector, quant=quant, split_sign=split_sign)


def make_coefficients(hashes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Contract A-4: the ``(A, Bc)`` permutation coefficients for one seed.

    ``a_i`` in ``[1, p)`` and ``b_i`` in ``[0, p)`` with ``p = 2**31 - 1``, as
    appendix B item 7 requires (keeps ``a_i * e`` inside int64).
    """
    if not isinstance(hashes, (int, np.integer)) or isinstance(hashes, bool):
        raise TypeError("hashes must be an integer")
    if int(hashes) <= 0:
        raise ValueError("hashes must be positive")
    return _cached_coefficients(int(hashes), int(seed))


def minhash_signature(
    multiplicities,
    coefficients_a,
    coefficients_b,
    quant: int = DEFAULT_QUANT,
) -> np.ndarray:
    """Contract A-4: the ``int64[K]`` MinHash signature of one multiplicity vector.

    ``QMAX`` is the encoding stride: an element ``(j, t)`` becomes
    ``e = j * (quant + 1) + t``, so the stride has to be passed together with the
    counts that produced it.
    """
    caps = np.asarray(multiplicities)
    a = np.asarray(coefficients_a, dtype=np.int64).ravel()
    b = np.asarray(coefficients_b, dtype=np.int64).ravel()
    if a.size == 0 or a.size != b.size:
        raise ValueError("coefficient arrays must be non-empty and the same length")
    if np.any(a <= 0) or np.any(a >= PRIME):
        raise ValueError("A coefficients must lie in [1, PRIME)")
    if np.any(b < 0) or np.any(b >= PRIME):
        raise ValueError("B coefficients must lie in [0, PRIME)")

    elements = multiset_elements(caps, quant=quant)
    if elements.max() >= (1 << 31):
        raise ValueError("encoded elements must stay below 2**31")
    hashed = (a[:, None] * elements[None, :] + b[:, None]) % PRIME
    return hashed.min(axis=1).astype(np.int64)


def generalized_jaccard(left, right, quant: int = DEFAULT_QUANT,
                        split_sign: bool = True) -> float:
    """Contract A-4: ``sum min / sum max`` of two vectors' multiplicity vectors."""
    left_counts = counts(left, quant=quant, split_sign=split_sign)
    right_counts = counts(right, quant=quant, split_sign=split_sign)
    if left_counts.shape != right_counts.shape:
        raise ValueError("both vectors must have the same dimension")
    union = float(np.maximum(left_counts, right_counts).sum())
    if union == 0.0:
        raise ValueError("both multisets are empty")
    return float(np.minimum(left_counts, right_counts).sum()) / union
