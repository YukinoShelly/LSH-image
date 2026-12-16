"""Partition-local packed SimHash filtering and bounded top-k reduction for Spark."""
import numpy as np

from lsh.angular import AngularIndex
from .query_batch import merge_top


def partition_top(items, queries, planes, k, block=4096):
    """Every gallery ID belongs to one block. Emit no more than k hits per query."""
    from itertools import islice

    items = iter(items)
    while rows := list(islice(items, block)):
        ids = np.asarray([i for i, _ in rows])
        vectors = np.stack([v for _, v in rows])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError("expected finite nonzero gallery vectors")
        vectors = vectors / norms
        index = AngularIndex(vectors, planes)
        for qid, vector in queries:
            found = index.positions(vector)
            found = found[ids[found] != qid]
            scores = vectors[found] @ vector
            best = np.lexsort((ids[found], -scores))[:k]
            hits = list(zip(ids[found[best]].tolist(), scores[best].tolist()))
            yield qid, (len(found), hits)


def angular_batch(gallery, queries, planes, k=100):
    """Broadcast the query batch and planes, then shuffle only partial top-k lists.

    As with the other pipeline entry points, gallery IDs must be unique.
    Callers may split large query sets into batches to bound broadcast size.
    """
    if type(k) is not int or k < 1:
        raise ValueError("positive integer k required")
    normalized = {}
    for qid, vector in queries:
        norm = np.linalg.norm(vector)
        if qid in normalized or not np.isfinite(norm) or norm == 0:
            raise ValueError("expected unique queries with finite nonzero vectors")
        normalized[int(qid)] = np.asarray(vector) / norm
    context = gallery.context
    params = context.broadcast((list(normalized.items()), planes))
    try:
        parts = gallery.mapPartitions(lambda it: partition_top(it, *params.value, k))
        result = parts.reduceByKey(lambda a, b: merge_top(a, b, k, ascending=False)).collectAsMap()
        return {qid: result.get(qid, (0, [])) for qid in normalized}
    finally:
        params.destroy()
