"""E7. Query Copydays variants against originals and optional Caltech negatives.

Only pairs from a method's own buckets can pass its verifier. False negatives
include positives missing from those buckets. The display graph uses fixed
thresholds, independent of the retrospective PR summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from eval.brute_force import load_feature_matrix
from features.phash import phash_from_bytes
from lsh.banding import band_keys
from lsh.mih import mih_keys
from lsh.simhash import make_hyperplanes, sign_batch
from pipeline.connected_components import connected_components
from pipeline.near_dup import self_join, SkewPolicy

SEED = 20240601
BANDS, ROWS = 128, 10
DISTANCE, COSINE = 7, .80
METHODS = ("pHash-MIH", "SimHash", "union")


def read_inputs(root, distractors):
    samples = {int(k): v for k, v in json.loads((root / "samples.json").read_text()).items()}
    gt = json.loads((root / "gt_copydays.json").read_text())
    truth = {int(q): int(g) for g, variants in gt.items() for q in variants}
    queries, gallery = sorted(truth), sorted(map(int, gt))
    if not queries or set(queries + gallery) != set(samples) or set(queries) & set(gallery):
        raise ValueError("incomplete Copydays ground truth")
    vectors, hashes, thumbs = {}, {}, {}
    sources = [(root, "copydays", "copydays")]
    if distractors:
        sources.append((distractors, "caltech256", "mini"))
    for directory, src, tier in sources:
        matrix, ids = load_feature_matrix(directory / f"features/raw_dinov2_{tier}.parquet")
        vectors.update(zip(map(int, ids), matrix))
        for shard in sorted((directory / "parquet" / src).glob("part-*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(columns=["id", "bytes"], batch_size=64):
                for rec in batch.to_pylist():
                    i = rec["id"]
                    hashes[i] = phash_from_bytes(rec["bytes"])
                    thumbs[i] = directory / "thumbnails" / f"{i}.jpg"
                    if src == "caltech256":
                        gallery.append(i)
    order = queries + gallery
    if len(set(order)) != len(order) or set(order) != set(hashes):
        raise ValueError("image IDs do not match Copydays and distractors")
    return (queries, gallery, truth, samples, thumbs, np.stack([vectors[i] for i in order]),
            np.array([hashes[i] for i in order], dtype=np.uint64))


def candidate_mask(sc, keys, n_queries, parts):
    """Spark B-5 self-join with a query/gallery split. Indices are local to this run."""
    rdd = sc.parallelize([(i, list(map(int, row))) for i, row in enumerate(keys)], parts)
    index = rdd.flatMap(lambda item: ((key, item[0]) for key in item[1]))
    pairs = self_join(index, SkewPolicy(mode="none"), partitions=parts, distinct=False)
    pairs = pairs.filter(lambda pair: pair[0] < n_queries <= pair[1]).distinct(parts)
    mask = np.zeros((n_queries, len(keys) - n_queries), dtype=bool)
    for i, j in pairs.toLocalIterator():
        mask[i, j - n_queries] = True
    return mask


def sweep(attack, truth, distances, cosines, mih, sim):
    """Use one monotone path through the two-dimensional union threshold grid."""
    total = int(truth.sum())
    if total != len(truth):
        raise ValueError("every variant needs one original")
    for d in range(65):
        tau = round(1 - d / 40, 3)
        a, b = mih & (distances <= d), sim & (cosines >= tau)
        for method, accepted in zip(METHODS, (a, b, a | b)):
            tp = int((truth & accepted).sum())
            fp = int(accepted.sum()) - tp
            yield dict(exp="e07", tier="Copydays", attack=attack, method=method,
                       source="control" if attack.startswith("control_") else "Copydays",
                       queries=len(truth), gallery=truth.shape[1], seed=SEED,
                       hd_max=d if method != METHODS[1] else "",
                       cos_min=tau if method != METHODS[0] else "",
                       tp=tp, fp=fp, fn=total - tp,
                       precision=round(tp / (tp + fp), 7) if tp + fp else "",
                       recall=round(tp / total, 7), f1=round(2 * tp / (total + tp + fp), 7))


def summarize(rows):
    for attack, method in sorted({(r["attack"], r["method"]) for r in rows}):
        group = [r for r in rows if (r["attack"], r["method"]) == (attack, method)]
        reliable = [r for r in group if (r["precision"] or 0) >= .95]
        best = max(group, key=lambda r: r["f1"])
        yield dict(best, recall_p95=max((r["recall"] for r in reliable), default=""))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_demo(sc, directory, parts, queries, gallery, truth, samples, thumbs,
                distances, cosines, mih, sim):
    directory.mkdir(parents=True, exist_ok=True)
    a, b = mih & (distances <= DISTANCE), sim & (cosines >= COSINE)
    positions = list(zip(*np.nonzero(a | b)))
    edges = [(queries[i], gallery[j]) for i, j in positions]
    labels = {}
    if edges:
        cc = connected_components(sc.parallelize(edges, parts), tier="Copydays", partitions=parts)
        if not cc.converged:
            raise RuntimeError("cluster labels did not converge")
        labels = dict(cc.labels.collect())

    def photo(i):
        dest = directory / f"{i}.jpg"
        shutil.copyfile(thumbs[i], dest)
        title = samples[i]["file"] if i in samples else f"Caltech-256 · {i}"
        return dict(image_id=str(i), title=title, thumbnail_url=f"/media/duplicates/{i}.jpg")

    pairs = []
    for (i, j), (q, g) in zip(positions, edges):
        kind = samples[q]["attack"]
        method = "两路命中" if a[i, j] and b[i, j] else METHODS[0 if a[i, j] else 1]
        pairs.append(dict(pair_id=f"{g}-{q}", label="真值匹配" if truth[q] == g else "误匹配",
                          cluster_id=str(labels[q]), variant_type=kind, verified=truth[q] == g,
                          left=photo(g), right=photo(q), hamming_distance=int(distances[i, j]),
                          threshold=DISTANCE, cosine_score=round(float(cosines[i, j]), 6),
                          cosine_threshold=COSINE, method=method))
    pairs.sort(key=lambda p: (p["variant_type"] != "strong", p["cluster_id"], p["pair_id"]))
    (directory / "pairs.json").write_text(json.dumps(dict(source="lsh", pairs=pairs), ensure_ascii=False))
    print(f"{len(pairs)} accepted pairs, {len(set(labels.values()))} clusters, "
          f"{sum(not p['verified'] for p in pairs)} false positives")


def main(argv=None):
    from common.spark_session import create_context

    parser = argparse.ArgumentParser(description="Copydays 原图检索、P-R 曲线与去重簇")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--distractors", type=Path, help="MINI 目录，仅加入 Caltech-256 干扰图")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--master", default="local[4]")
    parser.add_argument("--partitions", type=int, default=8)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    queries, gallery, truth, samples, thumbs, vectors, hashes = read_inputs(args.data, args.distractors)
    n = len(queries)
    target = np.equal.outer([truth[i] for i in queries], gallery)
    attacks = np.array([samples[q]["attack"] for q in queries])
    xor = hashes[:n, None] ^ hashes[None, n:]
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    distances = lut[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=2)
    cosines = np.clip(vectors[:n] @ vectors[n:].T, -1, 1)
    planes = make_hyperplanes(vectors.shape[1], BANDS, ROWS, SEED)
    keys = band_keys(sign_batch(vectors, planes, BANDS, ROWS), ROWS)
    sc = create_context(master=args.master, app_name="C-E7-Copydays")
    try:
        mih = candidate_mask(sc, [mih_keys(int(v)) for v in hashes], n, args.partitions)
        sim = candidate_mask(sc, keys, n, args.partitions)
        rows = []
        for kind in sorted(set(attacks)):
            group = attacks == kind
            rows.extend(sweep(kind, target[group], distances[group], cosines[group], mih[group], sim[group]))
        write_csv(args.out / "e07_pr_copydays.csv", rows)
        write_csv(args.out / "e07_summary_copydays.csv", list(summarize(rows)))
        export_demo(sc, args.data / "demo", args.partitions, queries, gallery, truth, samples,
                    thumbs, distances, cosines, mih, sim)
    finally:
        sc.stop()


if __name__ == "__main__":
    main()
