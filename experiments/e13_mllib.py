"""E13. Spark ML is an independent reference only, never the production retriever."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
import numpy as np

from common.config import load_config
from common.spark_session import create_session
from lsh.minhash import multiset_elements
from .retrieval_reference import dataset, exact, top, write_rows


def compare(model, data, vectors, q, ids, scores, distances, k):
    expected = top(scores, ids, q, k)
    start = perf_counter()
    fitted = model.fit(data)
    indexed = fitted.transform(data).cache()
    try:
        if indexed.count() != len(ids):
            raise ValueError("MLlib dropped rows during indexing")
        build_s = perf_counter() - start
        overlaps, counts, errors = [], [], []
        start = perf_counter()
        for i, query in enumerate(q):
            found = fitted.approxNearestNeighbors(indexed, vectors[query], k + 1,
                                                   distCol="distance").select("idx", "distance").collect()
            hits = [r for r in found if r.idx != query][:k]
            if len({row.idx for row in hits}) != len(hits):
                raise ValueError("Repeated MLlib neighbors")
            errors.extend(abs(row.distance - distances[i, row.idx]) for row in hits)
            counts.append(len(hits))
            overlaps.append(len(set(row.idx for row in hits).intersection(expected[i])) / k)
        query_s = perf_counter() - start
        if not errors or not np.isfinite(errors).all() or max(errors) > 1e-5:
            raise ValueError("MLlib distances disagree with exact reference")
        return dict(build_s=round(build_s, 4), query_s=round(query_s, 4),
                    compared=len(errors), max_distance_error=float(max(errors)),
                    mean_returned=round(float(np.mean(counts)), 4),
                    recall=round(float(np.mean(overlaps)), 7))
    finally:
        indexed.unpersist()


def run(root, out, tables=8, k=100, master="local[4]"):
    from pyspark.ml.feature import BucketedRandomProjectionLSH, MinHashLSH
    from pyspark.ml.linalg import Vectors
    config = load_config()
    x, ids, q, _ = dataset(root / "features/white_dinov2_mini.parquet", root / "parquet")
    quant = int(config.minhash["quant"])
    x = x.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    counts, cosine, jac = exact(x, q, quant)
    if tables <= 0 or not 0 < k < len(ids):
        raise ValueError("Invalid number of tables or neighbors")
    spark = create_session(master=master)
    results = []
    try:
        params = dict(inputCol="features", outputCol="hashes", numHashTables=tables, seed=config.seed)
        for kind in ["brp", "minhash"]:
            if kind == "brp":
                model = BucketedRandomProjectionLSH(bucketLength=.09, **params)
                vecs = [Vectors.dense(v) for v in x]
                scores, distances = cosine, np.sqrt(np.maximum(0, 2 - 2*cosine))
            else:
                model = MinHashLSH(**params)
                vecs = []
                for c in counts:
                    cols = multiset_elements(c, quant)
                    vecs.append(Vectors.sparse(len(c)*(quant+1), cols, np.ones(len(cols))))
                scores, distances = jac, 1-jac
            frame = spark.createDataFrame(list(enumerate(vecs)), ["idx", "features"])
            record = dict(exp="e13", tier="MINI", algo=kind, library=len(ids), queries=len(q),
                          tables=tables, seed=config.seed, topk=k, spark=spark.version)
            record.update(compare(model, frame, vecs, q, ids, scores, distances, k))
            print(record, flush=True)
            results.append(record)
    finally:
        spark.stop()
    write_rows(out / "e13_mllib_mini.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/mini"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--tables", type=int, default=8)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--master", default="local[4]")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
