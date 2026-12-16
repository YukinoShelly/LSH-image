"""Exact, self-excluding references and local candidate checks for E2/E6/E13."""
import csv
from pathlib import Path

import numpy as np

from eval.brute_force import align_ground_truth, load_feature_matrix, load_ground_truth
from lsh.minhash import counts
from lsh.simhash import project, sign_batch, make_hyperplanes
from lsh.multiprobe import probe_keys


def dataset(features, ground_truth):
    x, ids = load_feature_matrix(Path(features))
    groups, query = align_ground_truth(ids, *load_ground_truth(Path(ground_truth)))
    q = np.flatnonzero(query)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if len(np.unique(ids)) != len(x) or not np.isfinite(x).all() or (norms == 0).any():
        raise ValueError("Features need unique IDs and finite, nonzero vectors")
    if not len(q) or (groups[q] < 0).any():
        raise ValueError("Missing labelled queries")
    pos = groups[q, None] == groups[None, :]
    pos[np.arange(len(q)), q] = False
    if not pos.any(axis=1).all():
        raise ValueError("Query without a positive")
    return x / norms, ids, q, pos


def exact(x, q, quant=1000):
    # |A∩B|=(|A|+|B|-||A-B||_1)/2 for multiset counts.
    from scipy.spatial.distance import cdist
    c = np.stack([counts(v, quant) for v in x])
    mass = c.sum(axis=1)
    total = mass[q, None] + mass
    delta = cdist(c[q], c, metric="cityblock")
    jaccard = (total - delta) / (total + delta)
    cosine = np.clip(x[q] @ x.T, -1, 1)
    return c, cosine, jaccard


def top(scores, ids, queries, k):
    if not 0 < k < len(ids):
        raise ValueError("k must be smaller than the gallery")
    answer = []
    for row, query in zip(scores, queries, strict=True):
        ranked = np.lexsort((ids, -row))
        answer.append(ranked[ranked != query][:k])
    return np.array(answer)


def simhash_masks(x, queries, bands, rows, seed, probes):
    """One posting list per key. Build the union incrementally for m=0..probes."""
    planes = make_hyperplanes(x.shape[1], bands, rows, seed)
    codes = np.vstack([sign_batch(x[i:i+2048], planes, bands, rows)
                       for i in range(0, len(x), 2048)])
    projections = project(x[queries], planes)
    keys = np.array([probe_keys(v, bands, rows, probes) for v in projections])
    keys = keys.reshape(len(queries), bands, probes + 1) % (1 << rows)
    postings = []
    for col in codes.T:
        order = np.argsort(col, kind="stable")
        offsets = np.searchsorted(col[order], np.arange((1 << rows) + 1))
        postings.append((order, offsets))
    mask = np.zeros((len(queries), len(x)), dtype=bool)
    for m in range(probes + 1):
        for band, (order, offsets) in enumerate(postings):
            key = keys[:, band, m]
            for i, (start, end) in enumerate(zip(offsets[key], offsets[key + 1])):
                mask[i, order[start:end]] = True
        mask[np.arange(len(queries)), queries] = False
        yield mask.copy()


def write_rows(path, rows):
    if not rows:
        raise ValueError("No measurements")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
