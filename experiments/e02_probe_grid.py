"""Complete the 16 x 3 E2 grid on one local machine, outside Spark timing."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
from common.config import load_config
from pipeline.build_index import params_from_config
from .retrieval_reference import dataset, simhash_masks, write_rows


def measure(x, q, pos, config, grid):
    rows = []
    for b, r in grid:
        params = params_from_config(config, "simhash", bands=b, rows=r)
        for m, mask in enumerate(simhash_masks(x, q, b, r, params.seed, 2)):
            recalls = (mask & pos).sum(axis=1) / pos.sum(axis=1)
            rows.append(dict(b=b, r=r, m=m, seed=params.seed, queries=len(q), library=len(x),
                             positives=int(pos.sum()), mean_candidates=round(mask.sum(axis=1).mean(), 3),
                             cand_rate=round(mask.mean(), 8), recall=round(recalls.mean(), 8)))
    for row in rows:
        row["pareto"] = int(not any(
            a["recall"] >= row["recall"] and a["cand_rate"] <= row["cand_rate"] and
            (a["recall"] > row["recall"] or a["cand_rate"] < row["cand_rate"]) for a in rows))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", choices=["S","M"], required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--ground-truth", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    x, _, q, pos = dataset(args.features, args.ground_truth)
    rows = measure(x, q, pos, load_config(), product([16,32,64,128], [8,10,12,14]))
    write_rows(args.out / f"e02_probe_grid_{args.tier.lower()}.csv", rows)
    print(len(rows), "configurations", min((r for r in rows if r["recall"] >= .95),
                                          key=lambda r: r["cand_rate"], default=None))


if __name__ == "__main__":
    main()
