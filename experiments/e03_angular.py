"""Check the same packed SimHash search used in Flask against an exhaustive oracle."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from common.config import load_config
from eval.metrics import mean_ap
from lsh.angular import AngularIndex
from lsh.simhash import make_hyperplanes
from pipeline.build_index import params_from_config
from .retrieval_reference import dataset, write_rows


def measure(x, ids, q, pos, tier, seeds):
    scores = x[q] @ x.T
    scores[np.arange(len(q)), q] = -np.inf
    ranks = [np.lexsort((ids, -row))[:-1] for row in scores]
    labels = [np.flatnonzero(row) for row in pos]
    baseline = mean_ap(ranks, labels)
    exact = np.stack([row[:100] for row in ranks])
    del scores, ranks
    for seed in seeds:
        planes = make_hyperplanes(x.shape[1], 128, 10, seed)
        start = perf_counter()
        index = AngularIndex(x, planes)
        build_s = perf_counter() - start
        results, sizes, coverage, elapsed = [], [], [], []
        for i, neighbors in zip(q, exact, strict=True):
            start = perf_counter()
            found = index.positions(x[i])
            found = found[found != i]
            similarity = x[found] @ x[i]
            best = found[np.lexsort((ids[found], -similarity))[:100]]
            elapsed.append(1000 * (perf_counter() - start))
            sizes.append(len(found))
            results.append(best)
            coverage.append(np.isin(neighbors, found).mean())
        ap = mean_ap(results, labels)
        yield dict(exp="e03", tier=tier, seed=seed, bits=index.bits, radius=index.radius,
                   library=len(x), queries=len(q), signatures_scanned=len(index.codes),
                   code_bytes=index.codes.nbytes, mean_candidates=round(np.mean(sizes), 3),
                   cand_rate=round(np.mean(sizes)/len(x), 8), max_rate=round(max(sizes)/len(x), 8),
                   recall_at_100=round(np.mean(coverage), 8), brute_map=round(baseline, 8),
                   map_at_100=round(ap, 8), map_loss=round(baseline-ap, 8),
                   build_s=round(build_s, 4), median_search_ms=round(np.median(elapsed), 4),
                   p95_search_ms=round(np.percentile(elapsed, 95), 4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/full"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    cfg = load_config()
    seeds = [params_from_config(replace(cfg, seed=cfg.seed+i), "simhash", bands=128, rows=10).seed
             for i in range(5)]
    rows = []
    for tier in ("S", "M"):
        inputs = dataset(args.root / f"features/white_dinov2_{tier.lower()}.parquet",
                         args.root / f"gt_{tier}.parquet")
        for row in measure(*inputs, tier, seeds):
            rows.append(row)
            print(row, flush=True)
    write_rows(args.out / "e03_angular.csv", rows)


if __name__ == "__main__":
    main()
