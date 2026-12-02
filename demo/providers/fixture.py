"""Server-side deterministic fixtures identified by the original file SHA256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .interfaces import QueryImage, QueryValidationError, RankedHit, SearchOutcome


class ImageCatalog:
    def __init__(self, media_dir: str | Path | None = None):
        self.media_dir = (Path(media_dir) if media_dir is not None
                          else Path(__file__).resolve().parents[1] / "media").resolve()
        manifest = json.loads((self.media_dir / "manifest.json").read_text(encoding="utf-8"))
        self._records: dict[str, dict] = {}
        self._media_types: dict[str, str] = {}
        for record in manifest["images"]:
            image_id, filename = record["image_id"], record["filename"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("manifest filename must be a file within demo/media")
            path = self.media_dir / filename
            if path.resolve().parent != self.media_dir:
                raise ValueError("manifest image escapes demo/media")
            if image_id in self._records or record["thumbnail_url"] != "/media/" + filename:
                raise ValueError("manifest has duplicate IDs or an inconsistent media URL")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"fixture checksum mismatch: {image_id}")
            decoded = QueryImage.from_bytes(raw)
            if (decoded.width, decoded.height) != (record["width"], record["height"]):
                raise ValueError(f"fixture dimensions mismatch: {image_id}")
            self._records[image_id] = dict(record)
            self._media_types[filename] = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[decoded.format]
        self._manifest = manifest
        self._query_ids = manifest["queries"]
        self._ordered_ids = tuple(manifest["ordered_result_ids"])
        self._duplicate_pair = manifest["duplicate_pair"]
        references = [self._query_ids["hit"], self._query_ids["empty"], *self._ordered_ids,
                      self._duplicate_pair["left_id"], self._duplicate_pair["right_id"]]
        if any(image_id not in self._records for image_id in references):
            raise ValueError("manifest refers to an unknown fixture image")
        if len(self._ordered_ids) != len(set(self._ordered_ids)):
            raise ValueError("ordered fixture results must have unique IDs")
        hit_hash = self._records[self._query_ids["hit"]]["sha256"]
        empty_hash = self._records[self._query_ids["empty"]]["sha256"]
        if hit_hash == empty_hash:
            raise ValueError("hit and empty query fixtures must have different content")
        self._scenarios = {hit_hash: "hit", empty_hash: "empty"}

    def media_resource(self, filename: str) -> tuple[Path, str] | None:
        """Resolve only registered image files; never expose the manifest or code."""
        if not isinstance(filename, str) or filename not in self._media_types:
            return None
        path = self.media_dir / filename
        if path.resolve().parent != self.media_dir or not path.is_file():
            return None
        return path, self._media_types[filename]

    def query_from_id(self, image_id: str) -> QueryImage:
        if not isinstance(image_id, str) or image_id not in self._records:
            raise QueryValidationError("unknown_image_id", "没有找到该本地样例，请重新选择。")
        record = self._records[image_id]
        raw = (self.media_dir / record["filename"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"fixture checksum mismatch: {image_id}")
        return QueryImage.from_bytes(raw)

    def _public_image(self, image_id: str) -> dict:
        record = self._records[image_id]
        return {key: record[key] for key in ("image_id", "title", "thumbnail_url")}

    def examples_response(self) -> dict:
        return {"source": "fixture", "examples": [self._public_image(self._query_ids[scenario])
                                                     for scenario in ("hit", "empty")]}

    def duplicates_response(self) -> dict:
        pair = self._duplicate_pair
        return {"source": "fixture", "pairs": [{
            "pair_id": "demo-pair-01", "label": "演示图对",
            "left": self._public_image(pair["left_id"]),
            "right": self._public_image(pair["right_id"]),
            "variant_type": pair["variant_type"],
            "hamming_distance": None, "threshold": None,
        }]}

    def experiments_response(self) -> dict:
        return {"source": "none", "runs": []}


class FixtureSearchProvider:
    def __init__(self, media_dir: str | Path | None = None, *, catalog: ImageCatalog | None = None):
        if catalog is not None and media_dir is not None:
            raise ValueError("provide catalog or media_dir, not both")
        self.catalog = catalog if catalog is not None else ImageCatalog(media_dir)
        self._records = self.catalog._records
        self._scenarios = self.catalog._scenarios
        self._ordered_ids = self.catalog._ordered_ids

    def search(self, query: QueryImage, k: int = 10) -> SearchOutcome:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数。")
        if not isinstance(query, QueryImage):
            raise QueryValidationError("invalid_image", "检索输入必须是已解码的图片。")
        scenario = self._scenarios.get(query.sha256)
        if scenario is None:
            return SearchOutcome(status="algorithm_pending", source="none")
        if scenario == "empty":
            return SearchOutcome(status="ready", source="fixture")
        hits = tuple(RankedHit(rank=rank, image_id=image_id,
                               thumbnail_url=self._records[image_id]["thumbnail_url"])
                     for rank, image_id in enumerate(self._ordered_ids[:k], 1))
        return SearchOutcome(status="ready", source="fixture", results=hits)


    # Convenience helpers for direct fixture checks. HTTP routes use the separate
    # ImageCatalog, so a replacement SearchProvider only needs search().
    def query_from_id(self, image_id: str) -> QueryImage:
        return self.catalog.query_from_id(image_id)

    def examples_response(self) -> dict:
        return self.catalog.examples_response()

    def duplicates_response(self) -> dict:
        return self.catalog.duplicates_response()

    def experiments_response(self) -> dict:
        return self.catalog.experiments_response()
