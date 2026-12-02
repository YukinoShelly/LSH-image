#!/usr/bin/env python3
"""Check the read endpoints against their JSON fixtures on a running local server.

Uses the shared HTTP client and evidence writer. This program does not
start a service or change fixtures. Only the two read APIs and their left/right
image resources are requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from http_smoke import Smoke, local_base


FIXTURES = Path(__file__).resolve().parents[1] / "demo" / "fixtures"


class ReadViewsSmoke(Smoke):
    def fixture(self, name, endpoint):
        path = FIXTURES / name
        raw_fixture = path.read_bytes()
        expected = json.loads(raw_fixture)
        actual, _, record = self.request(name.removesuffix(".json"), "GET", endpoint, 200,
                                          json_response=True)
        record.update({"expected_fixture": "demo/fixtures/" + name,
                       "expected_fixture_sha256": hashlib.sha256(raw_fixture).hexdigest(),
                       "all_fields_equal_fixture": actual == expected})
        self.require(actual == expected, f"{endpoint}: response differs from frozen {name}; see recorded JSON")
        return actual

    def pair_image(self, pair_id, side, image):
        image_id, url = image["image_id"], image["thumbnail_url"]
        self.require(image_id in self.images, f"{pair_id}/{side}: image ID is absent from manifest")
        expected = self.images[image_id]
        self.require(url == expected["thumbnail_url"], f"{pair_id}/{side}: image URL differs from manifest")
        _, raw, record = self.request(f"{pair_id}-{side}-image", "GET", url, 200)
        digest = hashlib.sha256(raw).hexdigest()
        record.update({"pair_id": pair_id, "side": side, "image_id": image_id,
                       "media_sha256": digest, "expected_media_sha256": expected["sha256"]})
        self.require(digest == expected["sha256"], f"{pair_id}/{side}: HTTP image SHA-256 differs from manifest")
        self.fetched_media.add(url)

    def run(self):
        self.evidence["scope"] = "read endpoints and image resources"
        duplicates = self.fixture("duplicates.json", "/api/duplicates")
        self.require(duplicates["source"] == "fixture", "duplicates: source must identify fixture data")
        for pair in duplicates["pairs"]:
            self.require(pair["label"] == "演示图对", "duplicates: the pair must be labelled as a demonstration")
            self.require(pair["hamming_distance"] is None and pair["threshold"] is None,
                         "duplicates: uncomputed Hamming distance and threshold must be null")
            self.pair_image(pair["pair_id"], "left", pair["left"])
            self.pair_image(pair["pair_id"], "right", pair["right"])
        experiments = self.fixture("experiments.json", "/api/experiments")
        self.require(experiments == {"source": "none", "runs": []},
                     "experiments: no runs must be reported as source=none and runs=[]")
        self.evidence["interpretation"] = {
            "duplicates": "source=fixture、演示图对；hamming_distance=null 和 threshold=null 表示尚未计算，不是零距离或已验证阈值。",
            "experiments": "source=none 且 runs=[] 表示尚未运行实验；没有实测成绩或性能曲线。",
        }
        self.evidence["passed"] = True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--port", type=int, help="override the local service port")
    parser.add_argument("--output", type=Path, required=True, help="absolute path for local JSON evidence")
    args = parser.parse_args(argv)
    if not args.output.is_absolute():
        parser.error("--output must be an absolute JSON path")
    try:
        base_url = local_base(args.base_url, args.port)
    except ValueError as error:
        parser.error(str(error))
    smoke = ReadViewsSmoke(base_url, args.output)
    try:
        smoke.run()
    except Exception as error:
        smoke.save(error)
        raise
    smoke.save()
    print(f"PASS: {len(smoke.evidence['requests'])} real HTTP requests; frozen read views and image SHA-256 verified; evidence: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
