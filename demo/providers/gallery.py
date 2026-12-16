"""Read-only SimHash retrieval using the offline model, buckets and vectors."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import sqlite3
from threading import Lock

import numpy as np

from features.whiten import Whitening, l2_normalize
from lsh.angular import AngularIndex
from lsh.multiprobe import probe_keys
from lsh.simhash import project
from pipeline.query_batch import select_top
from .fixture import ImageCatalog
from .read_views import DuplicateGallery, experiments
from .interfaces import FeatureExtractor, QueryImage, QueryValidationError, RankedHit, SearchOutcome, SignatureScan


class LoadedIndex:
    """Keep features in memory and open independent read-only SQLite handles per request."""

    def __init__(self, directory):
        root = Path(directory).resolve()
        self._uri = (root / "index.sqlite3").as_uri() + "?mode=ro"
        arrays = root / "index.npz"
        with self.connect() as db:
            schema, digest = db.execute("SELECT format, arrays_sha256 FROM metadata").fetchone()
            if schema != 1 or sha256(arrays.read_bytes()).hexdigest() != digest:
                raise ValueError("索引版本不支持，或 NPZ 与 SQLite 不匹配")
            with np.load(arrays, allow_pickle=False) as data:
                self.model = str(data["model"])
                self.weight_version = str(data["weight_version"])
                self.tier = str(data["tier"])
                self.sizes = data["sizes"].tolist()
                self.bands, self.rows = int(data["bands"]), int(data["rows"])
                self.probes = int(data["probes"])
                self.planes = data["W"]
                self.whitening = Whitening(data["mu"], data["P"], data["eigenvalues"],
                                           int(data["train_rows"]))
                self.vectors = l2_normalize(data["vectors"])
                self.ids = data["ids"]
                self.positions = {int(i): n for n, i in enumerate(self.ids)}
            if (self.planes.shape != (self.whitening.output_dim, self.bands * self.rows)
                    or self.vectors.shape != (len(self.positions), self.whitening.output_dim)
                    or set(self.positions) != {i for i, in db.execute("SELECT id FROM photos")}
                    or db.execute("SELECT count(*) FROM buckets").fetchone()[0]
                    != len(self.positions) * self.bands):
                raise ValueError("索引缺少图片、桶或必要的特征")
        self.version = f"simhash-{self.tier}-{self.bands}x{self.rows}-{digest[:12]}"

    def connect(self):
        return closing(sqlite3.connect(self._uri, uri=True))

    def exact_ids(self, image: QueryImage):
        # Only exclude byte-identical registered images. No similarity threshold
        # or rank is inferred from the hash; close copies must remain searchable.
        digest = bytes.fromhex(image.sha256)
        with self.connect() as db:
            return {str(i) for i, in db.execute(
                "SELECT id FROM photos WHERE thumb_hash=? OR packed_hash=?", (digest, digest))}


class DeepFeatureExtractor:
    def __init__(self, index: LoadedIndex):
        import torch
        from features.extract import build_model

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.spec = build_model(index.model)
        self.index = index
        if (self.spec.dim != index.whitening.input_dim or
                index.weight_version and self.spec.weight_version != index.weight_version):
            raise ValueError("模型维度或权重版本与离线索引不符")
        self._lock = Lock()

    def extract(self, image: QueryImage):
        from features.extract import encode_images

        with self._lock:
            raw = encode_images([image.pixels], self.spec, self.index.sizes)[0]
        return self.index.whitening.transform(raw)


class SimHashCandidateRetriever:
    def candidates(self, vector, index: LoadedIndex, *, m: int | None = None) -> list[str]:
        probes = index.probes if m is None else m
        keys = probe_keys(project(vector, index.planes), index.bands, index.rows, probes)
        found = set()
        with index.connect() as db:
            # Stay below the SQLite variable limit even on older builds.
            for start in range(0, len(keys), 900):
                chunk = keys[start:start + 900]
                placeholders = ",".join("?" for _ in chunk)
                found.update(str(i) for i, in db.execute(
                    f"SELECT DISTINCT id FROM buckets WHERE key IN ({placeholders})", chunk))
        return list(found)


class CosineReranker:
    def __init__(self, index: LoadedIndex):
        self.index = index

    def rerank(self, vector, image_ids, k):
        if not image_ids:
            return ()
        ids = [int(i) for i in image_ids]
        rows = [self.index.positions[i] for i in ids]
        scores = self.index.vectors[rows] @ l2_normalize(vector)
        if not np.all(np.isfinite(scores)):
            raise ValueError("检索分数无效")
        _, ranked = select_top(list(zip(ids, scores)), k, ascending=False)
        return tuple(
            RankedHit(rank, str(i), f"/media/index/{i}.jpg", min(1., max(-1., score)))
            for rank, (i, score) in enumerate(ranked, 1)
        )


class LSHSearchProvider:
    def __init__(self, index: LoadedIndex, extractor: FeatureExtractor | None = None,
                 *, measure_recall: bool = False):
        self.index = index
        self.max_probes = min(2, index.rows)
        self.measure_recall = measure_recall
        self.extractor = DeepFeatureExtractor(index) if extractor is None else extractor
        self.retriever = SimHashCandidateRetriever()
        self.reranker = CosineReranker(index)
        self.angular = AngularIndex(index.vectors, index.planes)

    def _recall_at_100(self, vector, candidates, exclude):
        """Demo-only exact baseline. It never supplies results to the reranker."""
        if len(self.index.ids) - len(exclude) < 100:
            return None
        scores = self.index.vectors @ l2_normalize(vector)
        for image_id in exclude:
            scores[self.index.positions[int(image_id)]] = -np.inf
        order = np.lexsort((self.index.ids, -scores))[:100]
        truth = {str(i) for i in self.index.ids[order]}
        return len(truth.intersection(candidates)) / 100

    def search(self, query: QueryImage, k: int = 10, *, m: int | None = None,
               mode: str = "bands") -> SearchOutcome:
        if mode not in ("bands", "angular") or (mode == "angular" and m is not None):
            raise QueryValidationError("invalid_mode", "签名筛选不能与多探针参数同时使用。")
        if not isinstance(query, QueryImage):
            raise QueryValidationError("invalid_image", "检索输入必须是已解码的图片。")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数。")
        if m is not None and (type(m) is not int or not 0 <= m <= self.max_probes):
            raise QueryValidationError("invalid_m", f"当前索引支持 0 到 {self.max_probes} 个额外探针。")
        vector = self.extractor.extract(query)
        exclude = self.index.exact_ids(query)
        scan = None
        if mode == "angular":
            rows = self.angular.positions(vector)
            candidates = map(str, self.index.ids[rows])
            scan = SignatureScan(len(self.angular.codes), self.angular.bits, self.angular.radius)
        else:
            candidates = self.retriever.candidates(vector, self.index, m=m)
        ids = [i for i in candidates if i not in exclude]
        ranked = self.reranker.rerank(vector, ids, k)
        recall = self._recall_at_100(vector, ids, exclude) if self.measure_recall else None
        return SearchOutcome("ready", "lsh", ranked, candidate_count=len(ids),
                             recall_at_100=recall, signature_scan=scan)


class IndexCatalog(ImageCatalog):
    """Provide packed queries and indexed media, keeping the other views independent."""

    def __init__(self, index: LoadedIndex, *, results_dir=None, duplicates_dir=None):
        super().__init__()
        self.gallery = DuplicateGallery(duplicates_dir)
        self.results_dir = results_dir
        self.index = index
        with index.connect() as db:
            self.examples = {str(i): blob for i, blob in db.execute(
                "SELECT id, example FROM photos WHERE example IS NOT NULL ORDER BY position")}

    def examples_response(self):
        return {"source": "lsh", "examples": [
            {"image_id": i, "title": f"图库样例 {n}", "thumbnail_url": f"/media/examples/{i}.jpg"}
            for n, i in enumerate(self.examples, 1)]}

    def query_from_id(self, image_id):
        if image_id not in self.examples:
            raise QueryValidationError("unknown_image_id", "没有找到该图库样例，请重新选择。")
        return QueryImage.from_bytes(self.examples[image_id])

    def experiments_response(self):
        return experiments(self.results_dir)

    def duplicates_response(self):
        return self.gallery.response

    def media_resource(self, filename):
        if filename in self.gallery.files:
            return self.gallery.files[filename], "image/jpeg"
        if filename.startswith("duplicates/"):
            return None
        match = re.fullmatch(r"(index|examples)/([0-9]{1,19})\.jpg", filename)
        if not match:
            return super().media_resource(filename)
        kind, image_id = match.groups()
        if kind == "examples":
            blob = self.examples.get(image_id)
        elif int(image_id) in self.index.positions:
            with self.index.connect() as db:
                blob = db.execute("SELECT thumb FROM photos WHERE id=?", (int(image_id),)).fetchone()[0]
        else:
            return None
        return (BytesIO(blob), "image/jpeg") if blob else None
