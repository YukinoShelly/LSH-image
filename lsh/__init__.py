"""Hand-written LSH algorithms for the LSH-image project.

These modules are the pure NumPy reference implementation required by the
handbook: the Spark version must produce bit-identical signatures, and the
unit tests below them are a hard gate (handbook section 10).

Only the algorithm layer lives here. Image decoding, feature extraction and
the distributed pipeline belong to other packages.
"""

from .minhash import PRIME, MinHash, counts, multiset_elements
from .mih import (
    bit_sampling_collision,
    bucket_keys,
    hamming_distance,
    join_code,
    max_exact_distance,
    split_code,
)
from .simhash import SimHash, projection_matrix
from .params import (
    HANDBOOK_BANDS_GRID,
    HANDBOOK_ROWS_GRID,
    approximate_threshold,
    band_candidate_probability,
    grid_search,
    simhash_bit_collision,
    theoretical_candidate_rate,
    theoretical_recall,
)

__all__ = [
    "PRIME",
    "MinHash",
    "counts",
    "multiset_elements",
    "bit_sampling_collision",
    "bucket_keys",
    "hamming_distance",
    "join_code",
    "max_exact_distance",
    "split_code",
    "SimHash",
    "projection_matrix",
    "HANDBOOK_BANDS_GRID",
    "HANDBOOK_ROWS_GRID",
    "approximate_threshold",
    "band_candidate_probability",
    "grid_search",
    "simhash_bit_collision",
    "theoretical_candidate_rate",
    "theoretical_recall",
]
