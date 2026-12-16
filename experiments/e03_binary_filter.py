"""Measure both bucket fan-out and the budget for cosine reranking after Hamming filtering."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from common.config import load_config, derive_seed
from eval.metrics import average_precision
from lsh.simhash import make_hyperplanes, project
from pipeline.build_index import params_from_config
from .retrieval_reference import dataset, simhash_masks, top, write_rows


def binary_codes(matrix, bits, seed):
    if bits <= 0 or bits % 8:
        raise ValueError("use a positive multiple of eight bits")
    planes = make_hyperplanes(matrix.shape[1], bits // 8, 8, seed)
    return np.vstack([np.packbits(project(matrix[i:i+1024], planes) >= 0, axis=1)
                      for i in range(0, len(matrix), 1024)])


_BYTE_COUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


def shortlist(codes, ids, query, candidates, budget):
    if budget < 1:
        raise ValueError("non-positive budget")
    pool = np.flatnonzero(candidates)
    pool = pool[pool != query]
    xor = np.bitwise_xor(codes[pool], codes[query])
    count = np.bitwise_count(xor) if hasattr(np, "bitwise_count") else _BYTE_COUNT[xor]
    distance = count.sum(axis=1)
    return pool[np.lexsort((ids[pool], distance))[:budget]]


def measure(x, ids, q, pos, tier, bits=4096):
    config = load_config()
    b, r, m = 128, 8, 1
    seed = derive_seed(config, "binary-filter", bits)
    params = params_from_config(config, "simhash", bands=b, rows=r)
    start = perf_counter()
    code = binary_codes(x, bits, seed)
    for mask in simhash_masks(x, q, b, r, params.seed, m):
        pass
    index_s = perf_counter() - start
    budget = len(ids) // 20
    if budget < 100:
        raise ValueError("this experiment requires at least 2000 items")
    # Candidate selection sees only binary codes, bucket membership and IDs.
    start = perf_counter()
    selected = [shortlist(code, ids, i, hits, budget) for i, hits in zip(q, mask)]
    selection_s = perf_counter() - start
    start = perf_counter()
    ranked = []
    for i, found in zip(q, selected):
        score = x[found] @ x[i]
        ranked.append(found[np.lexsort((ids[found], -score))[:100]])
    rerank_s = perf_counter() - start
    exact = x[q] @ x.T
    oracle = top(exact, ids, q, 100)
    ap, baseline, recall, raw_recall = [], [], [], []
    for i, (candidates, result, truth) in enumerate(zip(selected, ranked, oracle)):
        labels = np.flatnonzero(pos[i])
        order = np.lexsort((ids, -exact[i]))
        baseline.append(average_precision(order[order != q[i]], labels))
        ap.append(average_precision(result, labels))
        raw_recall.append(mask[i, truth].mean())
        recall.append(len(set(candidates).intersection(truth)) / len(truth))
    return dict(tier=tier, library=len(x), queries=len(q), b=b, r=r, m=m, seed=params.seed,
                bits=bits, filter_seed=seed, budget=budget,
                raw_cand_rate=mask.mean(), raw_recall_at_100=np.mean(raw_recall),
                rerank_rate=np.mean([len(s) for s in selected]) / len(ids),
                recall_at_100=np.mean(recall), brute_map=np.mean(baseline), map_at_100=np.mean(ap),
                map_loss=np.mean(baseline)-np.mean(ap), index_and_probes_s=index_s,
                hamming_s=selection_s, rerank_s=rerank_s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data/full"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    args = parser.parse_args()
    rows = []
    for tier in ("S","M"):
        x, ids, q, pos = dataset(args.root / f"features/white_dinov2_{tier.lower()}.parquet",
                                 args.root / f"gt_{tier}.parquet")
        row = measure(x, ids, q, pos, tier)
        rows.append({key:round(float(v), 8) if isinstance(v, (float, np.floating)) else v
                     for key, v in row.items()})
        print(rows[-1], flush=True)
    write_rows(args.out / "e03_binary_filter.csv", rows)


if __name__ == "__main__":
    main()
