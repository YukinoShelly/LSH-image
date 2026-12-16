"""Upload labelled S queries and check against Python integer XOR and exact cosine."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pyarrow.parquet as pq

from .check_online import upload
from .retrieval_reference import dataset, write_rows


def verify(root, images, url):
    server = urlsplit(url)
    if server.scheme != "http" or server.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("verification requires a local HTTP service")
    x, ids, q, _ = dataset(root / "features/white_dinov2_s.parquet", root / "gt_S.parquet")
    with np.load(root / "index/index.npz", allow_pickle=False) as data:
        planes = data["W"]
    codes = []
    for start in range(0, len(x), 1024):
        signs = x[start:start+1024].astype(np.float64) @ planes >= 0
        codes.extend(int.from_bytes(row.tobytes(), "little") for row in np.packbits(signs, axis=1))
    bits = planes.shape[1]
    # Several Holidays IDs have identical JPEGs. Derive the exclusion set from
    # original packed bytes independently of the service's SQLite digest table.
    photos = {}
    groups = defaultdict(set)
    positions = {image_id: j for j, image_id in enumerate(ids)}
    for row in pq.read_table(images, columns=["id", "bytes"]).to_pylist():
        blob = row["bytes"]
        photos[row["id"]] = blob
        groups[sha256(blob).digest()].add(positions[row["id"]])
    rows = []
    for i in q:
        blob = photos[int(ids[i])]
        exclude = groups[sha256(blob).digest()]
        exact = x @ x[i]
        exact[list(exclude)] = -np.inf
        truth = np.lexsort((ids, -exact))[:100]
        payload = upload(server, blob, None, mode="angular")
        if payload.get("signature_scan") != dict(count=len(x), bits=bits, radius=bits*45//100):
            raise AssertionError("scan metadata differs from the exported gallery")
        code = codes[i]
        pool = np.array([j for j, other in enumerate(codes)
                         if j not in exclude and (code ^ other).bit_count() * 100 <= 45 * bits], dtype=int)
        scores = x[pool] @ x[i]
        best = np.lexsort((ids[pool], -scores))[:10]
        hits = payload["results"]
        same = [int(h["image_id"]) for h in hits] == ids[pool[best]].tolist()
        delta = max((abs(h["cosine_score"] - float(s)) for h, s in zip(hits, scores[best])), default=0)
        recall = np.isin(truth, pool).mean()
        rows.append(dict(qid=int(ids[i]), excluded=len(exclude), candidates=payload["candidate_count"], expected=len(pool),
                         recall=payload["recall_at_100"], expected_recall=recall, same_ids=same, delta=delta))
    failed = [r for r in rows if not r["same_ids"] or r["delta"] >= 1e-4
              or r["candidates"] != r["expected"] or r["recall"] != r["expected_recall"]]
    if not rows or failed:
        raise AssertionError(f"online discrepancy: {len(failed)} / {len(rows)}, {failed[:3]}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/full"))
    p.add_argument("--images", type=Path, help="Holidays Parquet with id, is_query and bytes")
    p.add_argument("--url", default="http://127.0.0.1:5056/")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    rows = verify(args.root, args.images or args.root / "parquet/holidays", args.url)
    write_rows(args.out / "c05_angular_s.csv", rows)
    print(f"{len(rows)} uploads, max absolute score error {max(r['delta'] for r in rows):.3g}")


if __name__ == "__main__":
    main()
