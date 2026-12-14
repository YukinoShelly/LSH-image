"""Hand-written LSH algorithms for the LSH-image project (member A's package).

These modules are the pure-NumPy reference implementation the handbook requires.
Two hard rules from v3.0 sections 4.2 and 16.3:

* **no PySpark imports here** -- B calls these inside ``mapPartitions``, C reuses
  them in Flask, and A's unit tests must run without starting Spark;
* **every random parameter is derived from** ``(config.seed, family, params)``
  via :func:`lsh.simhash.derive_seed`, so B and C reloading the same
  configuration get the same hyperplanes and MinHash coefficients.

Module map, following the A-1..A-5 task contract:

==================  =========================================================
``simhash``         A-1  ``make_hyperplanes`` / ``project`` / ``sign_batch``
``banding``         A-2  ``band_keys`` / ``minhash_band_keys``
``multiprobe``      A-2  ``probe_keys``
``params``          A-3  ``p_simhash`` / ``p_cand`` / ``predict_recall`` /
                         ``predict_cand_rate`` / ``choose_params``
``minhash``         A-4  ``to_multiset_counts`` / ``minhash_signature`` /
                         ``generalized_jaccard``
``mih``             A-5  ``bit_sample_keys`` / ``mih_keys`` / ``hamming``
==================  =========================================================
"""

from .banding import MINHASH_BAND_BASE, band_keys, minhash_band_keys
from .mih import (
    DEFAULT_SEGMENTS,
    bit_sample_keys,
    bit_sampling_collision,
    bucket_keys,
    hamming,
    hamming_distance,
    join_code,
    max_exact_distance,
    mih_keys,
    split_code,
)
from .minhash import (
    DEFAULT_QUANT,
    PRIME,
    MinHash,
    counts,
    generalized_jaccard,
    make_coefficients,
    minhash_signature,
    multiset_elements,
    to_multiset_counts,
)
from .multiprobe import probe_keys
from .params import (
    HANDBOOK_BANDS_GRID,
    HANDBOOK_ROWS_GRID,
    PARAMS_GRID_FIELDS,
    approximate_threshold,
    band_candidate_probability,
    choose_params,
    grid_search,
    p_cand,
    p_simhash,
    predict_cand_rate,
    predict_recall,
    simhash_bit_collision,
    theoretical_candidate_rate,
    theoretical_recall,
    write_params_grid_csv,
)
from .simhash import (
    SimHash,
    derive_seed,
    make_hyperplanes,
    project,
    projection_matrix,
    sign_batch,
)

__all__ = [
    # A-1
    "SimHash",
    "derive_seed",
    "make_hyperplanes",
    "project",
    "projection_matrix",
    "sign_batch",
    # A-2
    "MINHASH_BAND_BASE",
    "band_keys",
    "minhash_band_keys",
    "probe_keys",
    # A-3
    "HANDBOOK_BANDS_GRID",
    "HANDBOOK_ROWS_GRID",
    "PARAMS_GRID_FIELDS",
    "approximate_threshold",
    "band_candidate_probability",
    "choose_params",
    "grid_search",
    "p_cand",
    "p_simhash",
    "predict_cand_rate",
    "predict_recall",
    "simhash_bit_collision",
    "theoretical_candidate_rate",
    "theoretical_recall",
    "write_params_grid_csv",
    # A-4
    "DEFAULT_QUANT",
    "PRIME",
    "MinHash",
    "counts",
    "generalized_jaccard",
    "make_coefficients",
    "minhash_signature",
    "multiset_elements",
    "to_multiset_counts",
    # A-5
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
