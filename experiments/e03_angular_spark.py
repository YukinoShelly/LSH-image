"""Verify the Spark angular path against the exact oracle and the in-process index."""
import argparse
from pathlib import Path

import numpy as np

from common.config import load_config
from common.spark_session import create_context
from eval.metrics import mean_ap
from eval.spark_metrics import StageRecorder
from lsh.angular import AngularIndex
from lsh.simhash import make_hyperplanes
from pipeline.angular_batch import angular_batch
from pipeline.build_index import params_from_config, read_feature_rdd
from .retrieval_reference import dataset, top, write_rows


def measure(sc, root, tier):
    path = root / f"features/white_dinov2_{tier.lower()}.parquet"
    x, ids, q, pos = dataset(path, root / f"gt_{tier}.parquet")
    seed = params_from_config(load_config(), "simhash", bands=128, rows=10).seed
    planes = make_hyperplanes(x.shape[1], 128, 10, seed)
    queries = list(zip(ids[q].tolist(), x[q], strict=True))
    recorder = StageRecorder(sc)
    recorder.start()
    # The packed source may contain a single Parquet row group. Account for
    # the up-front distribution of vectors as well as the top-k reduction.
    gallery = read_feature_rdd(sc, path).partitionBy(8)
    results = angular_batch(gallery, queries, planes)
    cost = recorder.finish()
    reference = AngularIndex(x, planes)
    oracle = ids[top(x[q] @ x.T, ids, q, 100)]
    sizes, rankings, recall = [], [], []
    max_delta = 0.
    for i, truth in zip(q, oracle, strict=True):
        count, hits = results[int(ids[i])]
        found = reference.positions(x[i])
        found = found[found != i]
        scores = x[found] @ x[i]
        best = np.lexsort((ids[found], -scores))[:100]
        ranked = [image for image, _ in hits]
        if count != len(found) or ranked != ids[found[best]].tolist():
            raise AssertionError(f"Spark count or ranking mismatch for query {ids[i]}")
        delta = max((abs(float(score)-s) for score, (_, s) in zip(scores[best], hits)), default=0.)
        max_delta = max(max_delta, delta)
        sizes.append(count)
        rankings.append(ranked)
        recall.append(np.isin(truth, ranked).mean())
    if max_delta >= 1e-4:
        raise AssertionError(f"Spark score mismatch: {max_delta}")
    return dict(exp="e03", tier=tier, master=sc.master, partitions=gallery.getNumPartitions(),
                seed=seed, bits=reference.bits, radius=reference.radius, queries=len(q), library=len(ids),
                signatures_scanned=len(ids), cand_rate=round(np.mean(sizes)/len(x), 8),
                map_at_100=round(mean_ap(rankings, [ids[row] for row in pos]), 8),
                recall_at_100=round(np.mean(recall), 8), matched_top100=len(rankings),
                max_score_error=max_delta, stage_time_s=cost["stage_time_s"],
                shuffle_read_bytes=cost["shuffle_read_bytes"], shuffle_write_bytes=cost["shuffle_write_bytes"],
                cost_source=cost["source"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/full"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--master", default="local[4]")
    args = p.parse_args()
    sc = create_context(master=args.master, app_name="E3-Angular")
    try:
        rows = []
        for tier in ("S", "M"):
            rows.append(measure(sc, args.root, tier))
            print(rows[-1], flush=True)
        write_rows(args.out / "e03_angular_spark.csv", rows)
    finally:
        sc.stop()


if __name__ == "__main__":
    main()
