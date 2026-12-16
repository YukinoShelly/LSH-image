"""C-5 / C-6. Check multipart uploads against a fresh B-4 Spark run."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq

from common.config import load_config
from common.spark_session import create_context
from eval.brute_force import load_feature_matrix
from pipeline.build_index import build_index
from pipeline.query_batch import query_batch


def upload(server, blob, probes, *, mode="bands"):
    boundary = uuid4().hex
    body = bytearray()
    option = ("mode", "angular") if mode == "angular" else ("m", probes)
    for field, value in (("k", 10), option):
        body.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"'
                     f'\r\n\r\n{value}\r\n').encode())
    body.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
                 'filename="query.jpg"\r\nContent-Type: image/jpeg\r\n\r\n').encode())
    body.extend(blob)
    body.extend(f'\r\n--{boundary}--\r\n'.encode())
    conn = HTTPConnection(server.hostname, server.port, timeout=90)
    try:
        conn.request("POST", "/api/search", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        response = conn.getresponse()
        payload = json.loads(response.read())
        if response.status != 200 or (payload.get("source"), payload.get("status")) != ("lsh", "ready"):
            raise RuntimeError(f"expected live search, HTTP {response.status}")
        if "recall_at_100" not in payload:
            raise ValueError("start demo.app with --measure-recall")
        return payload
    finally:
        conn.close()


def check_row(row, probes, exact_top100, online):
    hits = online["results"]
    expected = row["topk_ids"][:10]
    delta = max((abs(float(hit["cosine_score"]) - float(score))
                 for hit, score in zip(hits, row["topk_scores"])), default=0.)
    return dict(m=probes, qid=int(row["qid"]), count=online["candidate_count"],
                offline_count=row["cand_count"], recall=online["recall_at_100"],
                offline_recall=len(set(row["topk_ids"]) & exact_top100) / 100,
                same_ids=[int(hit["image_id"]) for hit in hits] == list(expected),
                delta=delta)


def main(argv=None):
    parser = argparse.ArgumentParser(description="LSH 线上与离线排序一致性检查")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tier", default="S", choices=["S", "M"])
    parser.add_argument("--url", default="http://127.0.0.1:5056/")
    parser.add_argument("--step", type=int, default=10, help="按编号每隔多少张查询图抽取一张")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    server = urlsplit(args.url)
    if server.scheme != "http" or server.hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("only a local demo service can receive evaluation images")
    if args.step < 1:
        parser.error("--step must be positive")
    cfg = replace(load_config(args.config), tier=args.tier)
    images = pq.read_table(cfg.data_root / "parquet/holidays", columns=["id", "bytes"],
                           filters=[("is_query", "=", True)])
    queries = sorted(zip(images["id"].to_pylist(), images["bytes"].to_pylist()))[::args.step]
    if not queries:
        parser.error("empty Holidays query set")
    blobs = dict(queries)
    tier = args.tier.lower()
    vectors, ids = load_feature_matrix(cfg.features_dir / f"white_dinov2_{tier}.parquet")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    reference = {}
    for qid in blobs:
        scores = vectors @ vectors[ids == qid][0]
        scores[ids == qid] = -np.inf
        reference[qid] = set(ids[np.lexsort((ids, -scores))[:100]])

    evidence = []
    sc = create_context(master="local[4]", app_name="C5-verify")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(cfg, paths={**cfg.paths, "results_root": Path(tmp)})
            index = build_index(sc, config=cfg, with_stats=False)
            for probes in (0, 1, 2):
                result = query_batch(sc, config=cfg, index_result=index, topk=100,
                                     query_ids=list(blobs), probe_count=probes)
                if sorted(r["qid"] for r in result.rows) != sorted(blobs):
                    raise RuntimeError("Spark query IDs differ from sample")
                for row in result.rows:
                    qid = row["qid"]
                    response = upload(server, blobs[qid], probes)
                    evidence.append(check_row(row, probes, reference[qid], response))
    finally:
        sc.stop()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"c05_online_{tier}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=evidence[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(evidence)
    failed = [r for r in evidence if r["count"] != r["offline_count"] or not r["same_ids"]
              or r["recall"] != r["offline_recall"] or not r["delta"] < 1e-4]
    print(f"{len(evidence)} uploads, {len(failed)} failures, max delta {max(r['delta'] for r in evidence):.3g}")
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
