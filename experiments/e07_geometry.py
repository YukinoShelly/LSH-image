"""E7 extension. Spatial verification of four SimHash / pHash candidates per query.

Use one additional candidate to repeat the same decision with the true original
removed. The decision function never receives the original ID or attack labels.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from features.geometry import spatial_support
from lsh.simhash import make_hyperplanes, sign_batch
from .e07_neardup import BANDS, ROWS, SEED, DISTANCE, COSINE, read_inputs, write_csv

SHORTLIST = 4
MIN_SUPPORT = 24
MARGIN = 1.75


def choose(options):
    """Return (gallery column, support, runner-up support), or abstain."""
    ranked = sorted(options[:SHORTLIST], key=lambda pair: -pair[1])
    if not ranked:
        return None
    column, support = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0
    if support < MIN_SUPPORT or support < MARGIN * runner:
        return None
    return column, support, runner


def shortlist(vectors, hashes, n):
    """Rebuild the E7 per-band union in memory for the small Copydays benchmark."""
    planes = make_hyperplanes(vectors.shape[1], BANDS, ROWS, SEED)
    codes = sign_batch(vectors, planes, BANDS, ROWS)
    sim = np.zeros((n, len(vectors)-n), dtype=bool)
    for band in codes.T:
        sim |= np.equal.outer(band[:n], band[n:])
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    xor = hashes[:n, None] ^ hashes[None, n:]
    distances = lut[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=2)
    cosines = np.clip(vectors[:n] @ vectors[n:].T, -1, 1)
    # Any pair within seven bits shares at least one of the eight MIH bytes.
    phash = distances <= DISTANCE
    baseline = phash | (sim & (cosines >= COSINE))
    picks = []
    for row, scores in zip(sim | phash, cosines, strict=True):
        pool = np.flatnonzero(row)
        picks.append(pool[np.argsort(-scores[pool], kind="stable")[:SHORTLIST+1]])
    return picks, baseline, cosines, distances


def evaluate(queries, gallery, truth, samples, patches, picks, baseline):
    matches, records = {}, []
    for i, q in enumerate(queries):
        options = [(j, spatial_support(patches[q], patches[gallery[j]])) for j in picks[i]]
        chosen = choose(options)
        if chosen:
            matches[i] = chosen
        target = truth[q]
        missing = choose([(j, score) for j, score in options if gallery[j] != target])
        original = [gallery[j] for j in np.flatnonzero(baseline[i])]
        for method, found, absent in (
            ("union", original, any(g != target for g in original)),
            ("geometry", [gallery[chosen[0]]] if chosen else [], missing is not None),
        ):
            tp = int(target in found)
            records.append((samples[q]["attack"], method, target % 5 == 0, tp, len(found)-tp, int(absent)))
    rows = []
    for split, holdout in (("dev", False), ("holdout", True), ("all", None)):
        for kind, method in sorted({r[:2] for r in records}):
            stats = [r[3:] for r in records if r[:2] == (kind, method)
                     and (holdout is None or r[2] == holdout)]
            if not stats:
                continue
            tp, fp, missing_fp = map(int, np.sum(stats, axis=0))
            n = len(stats)
            rows.append(dict(exp="e07", attack=kind, split=split, method=method, queries=n,
                             gallery=len(gallery), tp=tp, fp=fp, fn=n-tp, tn=n*(len(gallery)-1)-fp,
                             precision=round(tp/(tp+fp), 8) if tp+fp else "",
                             recall=round(tp/n, 8), absent_false_accepts=missing_fp,
                             absent_rejects=n-missing_fp))
    return matches, rows


def export(root, matches, queries, gallery, samples, truth, thumbs, cosines, distances):
    directory = root / "demo/geometry"
    directory.mkdir(parents=True, exist_ok=True)

    def image(i):
        shutil.copyfile(thumbs[i], directory / f"{i}.jpg")
        title = samples[i]["file"] if i in samples else f"Caltech-256 · {i}"
        return dict(image_id=str(i), title=title, thumbnail_url=f"/media/duplicates/geometry/{i}.jpg")

    pairs = []
    for i, (j, support, runner) in matches.items():
        q, g = queries[i], gallery[j]
        # At most one output per variant, so each component is a star around g.
        pairs.append(dict(pair_id=f"{g}-{q}", cluster_id=str(g), variant_type=samples[q]["attack"],
                          label="真值匹配" if truth[q] == g else "误匹配", verified=truth[q] == g,
                          left=image(g), right=image(q), method="局部几何校验",
                          hamming_distance=int(distances[i,j]), threshold=None,
                          cosine_score=round(float(cosines[i,j]), 6), support=support, runner=runner,
                          min_support=MIN_SUPPORT, margin=MARGIN))
    pairs.sort(key=lambda p: (p["variant_type"] != "strong", p["cluster_id"], p["pair_id"]))
    (directory / "pairs.json").write_text(json.dumps(dict(source="lsh", pairs=pairs), ensure_ascii=False))


def main():
    import torch
    from features.local_patches import extract_patches

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/copydays"))
    parser.add_argument("--distractors", type=Path, default=Path("data/mini"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    q, g, truth, samples, thumbs, vectors, hashes = read_inputs(args.data, args.distractors)
    picks, baseline, cosines, distances = shortlist(vectors, hashes, len(q))
    wanted = set(q) | {g[j] for row in picks for j in row}
    patches = extract_patches([args.data / "parquet/copydays", args.distractors / "parquet/caltech256"], wanted)
    matches, rows = evaluate(q, g, truth, samples, patches, picks, baseline)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "e07_geometry.csv", rows)
    export(args.data, matches, q, g, samples, truth, thumbs, cosines, distances)
    print(f"{len(matches)} matches, {len(q)-len(matches)} abstentions")


if __name__ == "__main__":
    main()
