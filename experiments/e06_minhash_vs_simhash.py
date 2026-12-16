"""E6: measure estimation error, retrieval and candidate cost on the same queries."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from common.config import load_config
from eval.metrics import average_precision
from lsh.minhash import MinHash, PRIME
from pipeline.build_index import params_from_config
from .retrieval_reference import dataset, exact, simhash_masks, top, write_rows


def signatures(counts, model):
    """Prefix minima per coordinate reproduce MinHash over 1..count tokens."""
    if counts.ndim != 2 or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("expected a matrix of integer multiplicities")
    if len(counts) == 0 or np.any(counts < 0) or np.any(counts.sum(axis=1) == 0):
        raise ValueError("empty or negative multiset")
    n, dim = counts.shape
    if counts.max() > model.quant or dim * (model.quant + 1) > PRIME:
        raise ValueError("encoded token out of range")
    a, b = model.coefficients
    # Only allocate the observed prefix for each dimension.
    sizes = counts.max(axis=0) + 1
    start = np.cumsum(sizes) - sizes
    coord = np.repeat(np.arange(dim), sizes)
    tokens = coord * (model.quant + 1) + np.arange(len(coord)) - start[coord]
    lookup = ((tokens[:, None] * a + b) % PRIME).astype(np.int32)
    lookup[start] = PRIME
    for offset, length in zip(start, sizes):
        block = lookup[offset:offset+length]
        np.minimum.accumulate(block, axis=0, out=block)
    out = np.empty((n, model.hashes), dtype=np.int32)
    for i in range(0, n, 64):
        out[i:i+64] = lookup[start + counts[i:i+64]].min(axis=1)
    return out


def minhash_mask(sig, queries, rows):
    """Compare the complete band tuples. No hash collision can add a match."""
    n, k = sig.shape
    if rows < 1 or k % rows:
        raise ValueError("signature length must be divisible by rows")
    mask = np.zeros((len(queries), n), dtype=bool)
    for j in range(0, k, rows):
        band = np.ascontiguousarray(sig[:, j:j+rows])
        keys = band.view(np.dtype((np.void, band.dtype.itemsize * rows))).ravel()
        order = keys.argsort()
        sorted_keys = keys[order]
        lo = np.searchsorted(sorted_keys, keys[queries])
        hi = np.searchsorted(sorted_keys, keys[queries], side="right")
        for i, (start, end) in enumerate(zip(lo, hi)):
            mask[i, order[start:end]] = True
    mask[np.arange(len(queries)), queries] = False
    return mask


def score(mask, ids, positives, cosine, cosine_top, jaccard_top):
    def coverage(reference):
        return float(np.take_along_axis(mask, reference, axis=1).mean())
    ap = []
    for hit, target, sim in zip(mask, positives, cosine):
        idx = np.flatnonzero(hit)
        order = idx[np.lexsort((ids[idx], -sim[idx]))][:cosine_top.shape[1]]
        ap.append(average_precision(ids[order], ids[target]))
    return dict(cand_rate=mask.mean(), recall_cosine=coverage(cosine_top),
                recall_jaccard=coverage(jaccard_top), map_at_k=np.mean(ap))


def run(features, ground_truth, tier, out, lengths=(32, 64, 128, 256)):
    config = load_config()
    x, ids, queries, pos = dataset(features, ground_truth)
    quant = int(config.minhash["quant"])
    counts, cosine, jac = exact(x, queries, quant)
    k = min(100, len(x)-1)
    cos_top, jac_top = (top(scores, ids, queries, k) for scores in (cosine, jac))
    # Balanced error sample: all labelled positives + the same number of random negatives.
    ii, jj = np.where(pos)
    rng = np.random.default_rng(config.seed)
    negatives = np.array([rng.choice(np.flatnonzero(~pos[i] & (ids != ids[queries[i]])))
                          for i in ii])
    ii, jj = np.tile(ii, 2), np.r_[jj, negatives]
    target = jac[ii, jj]
    records = []
    for hashes in lengths:
        for algo, r in [("minhash", 2), ("minhash", 4), ("minhash", 8), ("simhash", 8)]:
            b = hashes // r
            p = params_from_config(config, algo, bands=b, rows=r, hashes=hashes)
            start = perf_counter()
            if algo == "minhash":
                sig = signatures(counts, MinHash(hashes, p.seed, quant))
                mask = minhash_mask(sig, queries, r)
            else:
                mask = next(simhash_masks(x, queries, b, r, p.seed, 0))
            elapsed = perf_counter() - start
            row = dict(exp="e06", tier=tier, algo=algo, hashes=hashes, b=b, r=r, seed=p.seed,
                       queries=len(queries), library=len(ids), topk=k, pairs="", mse="",
                       theory_mse="", candidate_s=elapsed)
            if algo == "minhash":
                estimate = (sig[queries[ii]] == sig[jj]).mean(axis=1)
                row.update(pairs=len(target), mse=np.mean((estimate - target)**2),
                           theory_mse=np.mean(target * (1-target)) / hashes)
            row.update(score(mask, ids, pos, cosine, cos_top, jac_top))
            records.append({key: round(float(value), 8) if isinstance(value, (float, np.floating))
                            else value for key, value in row.items()})
            print(algo, b, r, records[-1]["recall_cosine"], records[-1]["recall_jaccard"], flush=True)
    write_rows(Path(out) / f"e06_comparison_{tier.lower()}.csv", records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--tier", choices=["S","M","MINI"], required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
