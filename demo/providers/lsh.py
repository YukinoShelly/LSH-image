"""Real LSH search provider -- task C-5 of handbook v3.0 section 15.

Handbook 887 lists the five components this module has to provide, and each one
is a protocol from :mod:`demo.providers.interfaces`:

=====================  ===================  ==================================
component              protocol             what it does here
=====================  ===================  ==================================
``DeepFeatureExtractor`` ``FeatureExtractor`` same model/preprocessing as the
                                            offline extraction, then the exported
                                            ``mu``/``P`` whitening and L2
``SimHashCandidateRetriever`` ``CandidateRetriever`` projects with the exported
                                            ``W`` and probes the SQLite buckets
``CosineReranker``     ``Reranker``         exact cosine, scores in [-1, 1],
                                            contiguous one-based ranks
``LoadedIndex``        ``SearchIndex``      one exported directory, ``version``
                                            names parameters *and* tier
``LSHSearchProvider``  ``SearchProvider``   ``status=ready``, ``source=lsh``
=====================  ===================  ==================================

Three design decisions worth stating, because they are what make the served
answers the same numbers the offline experiment reported:

1. **The provider never recomputes an index.**  ``demo/export_index.py`` writes
   the hyperplanes, the whitening parameters, the library vectors and the bucket
   table; this module only reads them (``np.load`` + ``sqlite3``).  No Spark, no
   Parquet, no ``~/data`` paths other than the thumbnail files.
2. **Query keys come from ``lsh/``.**  ``lsh.simhash.project`` and
   ``lsh.multiprobe.probe_keys`` are the same two calls ``pipeline/query_batch.py``
   makes, so a probe here and a probe in B-4 agree by construction rather than by
   review, and multi-probe (``m``) is available without a second code path.
3. **A query that is itself in the library is not its own hit.**  Handbook 9.2
   defines ``ranked_ids`` as excluding the query, and ``eval.metrics`` scores that
   way; uploading one of the library images is exactly that case.  The exclusion
   is by *numerical identity* (cosine >= 1 - 1e-5), so a re-encoded or cropped
   near duplicate -- cosine around 0.9 -- still competes normally.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading

import numpy as np

from .fixture import ImageCatalog
from .interfaces import QueryImage, QueryValidationError, RankedHit, SearchOutcome
from ..results_view import ResultViewsMixin

__all__ = [
    "CosineReranker",
    "DeepFeatureExtractor",
    "LSHSearchProvider",
    "LoadedIndex",
    "LshImageCatalog",
    "PROBE_LIMIT",
    "SimHashCandidateRetriever",
    "THUMBNAIL_PREFIX",
    "build_lsh_provider",
]

#: Artifact names written by ``demo/export_index.py``.
INDEX_NPZ = "index.npz"
BUCKETS_SQLITE = "buckets.sqlite"
META_JSON = "meta.json"

#: ``/media/lsh/<id>.jpg`` is the URL the provider hands out for library images.
THUMBNAIL_PREFIX = "lsh"

#: Cosine at or above ``1 - tolerance`` means "this *is* the query image".
#: 1e-5 is 100x tighter than the whitening noise of a re-encoded JPEG, so only a
#: numerically identical image is dropped.
SELF_MATCH_TOLERANCE = 1e-5

#: ``buckets.ids`` blocks are little-endian int64 (see ``demo/export_index.py``).
POSTING_DTYPE = "<i8"

#: Keys per SQL statement. Stays under SQLite's default 999 bound parameters even
#: when the caller probes ``bands * (1 + m)`` of them.
LOOKUP_CHUNK = 400


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------


class LoadedIndex:
    """One exported directory, opened read-only.

    Implements :class:`demo.providers.interfaces.SearchIndex`: ``version`` is the
    only method the protocol requires, and it is read from ``meta.json`` so a
    response can name the exact parameters and tier that produced it.
    """

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        meta_path = self.directory / META_JSON
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"{self.directory} 不是 C-5 导出目录：缺少 {META_JSON}"
                f"（先跑 python -m demo.export_index）"
            )
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("algo") != "simhash":
            raise ValueError(
                f"演示检索器只实现了 SimHash（handbook C-5），导出物是 {self.meta.get('algo')!r}"
            )

        with np.load(self.directory / INDEX_NPZ) as data:
            self.hyperplanes = np.asarray(data["W"], dtype=np.float64)
            self._ids = np.asarray(data["db_ids"], dtype=np.int64)
            self._vectors = np.asarray(data["db_vectors"], dtype=np.float32)

        self.bands = int(self.meta["bands"])
        self.rows = int(self.meta["rows"])
        self.dim = int(self.meta["dim"])
        if self.hyperplanes.shape != (self.dim, self.bands * self.rows):
            raise ValueError(
                f"index.npz 的 W 形状 {self.hyperplanes.shape} 与 meta.json 的 "
                f"{self.dim} x {self.bands}*{self.rows} 不一致"
            )
        if self._vectors.shape != (self._ids.size, self.dim):
            raise ValueError(
                f"index.npz 的库特征形状 {self._vectors.shape} 与 "
                f"({self._ids.size}, {self.dim}) 不一致"
            )
        self._rows = {int(image_id): row for row, image_id in enumerate(self._ids.tolist())}
        if len(self._rows) != self._ids.size:
            raise ValueError("index.npz 的 db_ids 有重复")
        self._vectors.setflags(write=False)
        self.hyperplanes.setflags(write=False)

        self.thumbnails_root = Path(self.meta["thumbnails_root"])
        self._connection = sqlite3.connect(
            f"file:{(self.directory / BUCKETS_SQLITE).as_posix()}?mode=ro",
            uri=True, check_same_thread=False,
        )
        self._lock = threading.Lock()
        self._thumbnails = {
            int(image_id): str(value)
            for image_id, value in self._connection.execute("SELECT id, thumbnail FROM images")
        }
        missing = [int(image_id) for image_id in self._ids.tolist()
                   if int(image_id) not in self._thumbnails]
        if missing:
            raise ValueError(f"buckets.sqlite 缺 {len(missing)} 个缩略图映射，例如 {missing[:5]}")

    # ---- SearchIndex ----------------------------------------------------

    @property
    def version(self) -> str:
        return str(self.meta.get("version", "unknown"))

    # ---- lookups used by the candidate retriever and the reranker --------

    @property
    def images(self) -> int:
        return int(self._ids.size)

    def lookup(self, keys) -> list[int]:
        """Return the union of the given buckets as ascending unique image ids."""
        wanted = sorted({int(key) for key in keys})
        if not wanted:
            return []
        blocks: list[np.ndarray] = []
        with self._lock:
            for start in range(0, len(wanted), LOOKUP_CHUNK):
                chunk = wanted[start:start + LOOKUP_CHUNK]
                placeholders = ",".join("?" * len(chunk))
                cursor = self._connection.execute(
                    f"SELECT ids FROM buckets WHERE band_key IN ({placeholders})", chunk
                )
                blocks.extend(np.frombuffer(blob, dtype=POSTING_DTYPE) for (blob,) in cursor)
        if not blocks:
            return []
        return np.unique(np.concatenate(blocks)).tolist()

    def vectors_for(self, image_ids) -> np.ndarray:
        """Row-aligned float32 matrix of the given image ids.

        An unknown id means the caller and the index disagree, which the
        ``CandidateRetriever`` protocol says must be an error rather than an
        empty result.
        """
        rows = []
        for value in image_ids:
            row = self._rows.get(int(value))
            if row is None:
                raise KeyError(f"图库索引里没有 id={value!r}")
            rows.append(row)
        if not rows:
            return np.empty((0, self.dim), dtype=np.float32)
        return self._vectors[np.asarray(rows, dtype=np.int64)]

    # ---- thumbnails ------------------------------------------------------

    def thumbnail_url(self, image_id) -> str:
        value = int(image_id)
        if value not in self._thumbnails:
            raise KeyError(f"图库索引里没有 id={value!r} 的缩略图")
        return f"/media/{THUMBNAIL_PREFIX}/{value}.jpg"

    def thumbnail_file(self, filename) -> Path | None:
        """Resolve ``lsh/<id>.jpg`` to an existing thumbnail file, else ``None``.

        Only ids present in the exported mapping are resolvable, and the joined
        path must stay inside ``thumbnails_root`` -- the same guard the fixture
        catalog applies to ``demo/media``.
        """
        if not isinstance(filename, str) or not filename.startswith(THUMBNAIL_PREFIX + "/"):
            return None
        stem = filename.split("/", 1)[1]
        if not stem.endswith(".jpg"):
            return None
        try:
            image_id = int(stem[:-4])
        except ValueError:
            return None
        relative = self._thumbnails.get(image_id)
        if relative is None:
            return None
        path = (self.thumbnails_root / relative).resolve()
        if self.thumbnails_root.resolve() not in path.parents:
            return None
        return path if path.is_file() else None

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    # ---- whitening parameters, for the extractor -------------------------

    def whitening(self):
        """``features.whiten.Whitening`` loaded from the exported ``index.npz``.

        The export stores contract B-2's ``mu``/``P``/``eigenvalues``/``train_rows``
        layout, so the demo whitens with the same class and the same arithmetic
        the offline extraction used.
        """
        from features.whiten import load_params

        return load_params(self.directory / INDEX_NPZ)


# ---------------------------------------------------------------------------
# Feature extractor
# ---------------------------------------------------------------------------


class DeepFeatureExtractor:
    """``FeatureExtractor``: same model and preprocessing as offline, then whiten.

    Construction loads the model, so it happens once at service start. ``torch``
    is imported lazily: the rest of this module (and every test that injects its
    own extractor) works without it.

    Pixels, not files: ``QueryImage.pixels`` is already EXIF-oriented RGB, which
    matches the offline extraction for every image whose EXIF orientation is 1 and
    is the *better* answer when it is not (the offline path cannot see EXIF once
    the JPEG is inside a Parquet blob).
    """

    def __init__(self, index: LoadedIndex, *, model: str | None = None,
                 scales=(1.0,), threads: int | None = None):
        import torch

        from features.extract import build_model, scale_sizes

        self.index = index
        self.model = str(model or index.meta.get("model", "dinov2"))
        self.scales = tuple(float(scale) for scale in scales)
        self.spec = build_model(self.model)
        self.sizes = scale_sizes(self.model, self.scales)
        self.whitening = index.whitening()
        if self.spec.dim != self.whitening.input_dim:
            raise ValueError(
                f"{self.model} 输出 {self.spec.dim} 维，但导出的白化参数输入是 "
                f"{self.whitening.input_dim} 维：模型与白化参数不配套"
            )
        self._torch = torch
        if threads is not None:
            torch.set_num_threads(max(1, int(threads)))

    def extract(self, image: QueryImage) -> np.ndarray:
        """Return the unit float32 whitened feature of one decoded query image."""
        torch = self._torch
        pixels = getattr(image, "pixels", None)
        if pixels is None:
            raise QueryValidationError("invalid_image", "检索输入必须是已解码的图片。")

        accumulated: np.ndarray | None = None
        for size in self.sizes:
            tensor = self.spec.transform_for_size(int(size))(pixels).unsqueeze(0)
            with torch.inference_mode():
                output = self.spec.encode(tensor).detach().to(torch.float32).cpu().numpy()[0]
            accumulated = output if accumulated is None else accumulated + output

        raw = np.asarray(accumulated, dtype=np.float32) / float(len(self.sizes))
        if raw.shape != (self.whitening.input_dim,):
            raise ValueError(
                f"提取出 {raw.shape} 维特征，期望 ({self.whitening.input_dim},)"
            )
        norm = float(np.linalg.norm(raw))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("提取出的特征向量长度为 0，无法做余弦检索")
        return self.whitening.transform(raw / norm)


# ---------------------------------------------------------------------------
# Candidate retriever and reranker
# ---------------------------------------------------------------------------


class SimHashCandidateRetriever:
    """``CandidateRetriever``: probe the exported bucket table.

    ``probes`` is the multi-probe ``m`` of handbook 7.4: each band contributes its
    own key plus the ``m`` flipped variants closest to the hyperplane, so a query
    costs ``bands * (1 + m)`` point lookups.  Candidate order carries no ranking
    meaning (the protocol says so); ids come back ascending so that equal scores
    are still broken the same way offline ``query_batch`` breaks them.
    """

    def __init__(self, index: LoadedIndex, probes: int = 0):
        self.index = index
        self.probes = int(probes)
        if not 0 <= self.probes <= index.rows:
            raise ValueError(f"probes(m) 必须在 0 到 r={index.rows} 之间，收到 {probes}")

    def probe_keys(self, vector) -> list[int]:
        """The bucket keys one query vector asks for (handbook A-2)."""
        from lsh.multiprobe import probe_keys
        from lsh.simhash import project

        values = np.asarray(vector, dtype=np.float64)
        if values.ndim != 1 or values.size != self.index.dim:
            raise ValueError(f"查询向量应为 ({self.index.dim},)，收到 {values.shape}")
        projections = project(values.reshape(1, -1), self.index.hyperplanes)[0]
        return probe_keys(projections, self.index.bands, self.index.rows, self.probes)

    def candidates(self, vector, index: LoadedIndex | None = None) -> list[str]:
        target = self.index if index is None else index
        if target is not self.index:
            raise ValueError("SimHashCandidateRetriever 绑定了一个索引，不能换用另一个")
        return [str(image_id) for image_id in target.lookup(self.probe_keys(vector))]


class CosineReranker:
    """``Reranker``: exact cosine against the exported library vectors.

    Ties break on ascending image id, exactly like ``pipeline.query_batch``'s
    ``select_top`` -- otherwise the demo and E3 could report a different Top-k
    order for identical scores.

    ``exclude_self_tolerance`` drops the hit that *is* the query (handbook 9.2:
    ``ranked_ids`` never contains the query).  Pass ``None`` to keep it.
    """

    def __init__(self, index: LoadedIndex,
                 exclude_self_tolerance: float | None = SELF_MATCH_TOLERANCE):
        self.index = index
        self.exclude_self_tolerance = exclude_self_tolerance

    def score(self, vector, image_ids) -> list[tuple[float, int]]:
        """``[(cosine, id)]`` sorted best-first, before any truncation."""
        ids = [int(value) for value in image_ids]
        if not ids:
            return []
        matrix = self.index.vectors_for(ids)
        query = np.asarray(vector, dtype=np.float32)
        if query.shape != (self.index.dim,):
            raise ValueError(f"查询向量应为 ({self.index.dim},)，收到 {query.shape}")
        scores = matrix @ query
        if not np.all(np.isfinite(scores)):
            raise ValueError("余弦分数出现非有限值")
        # float32 dot products of unit vectors can overshoot 1 by ~1e-7; the API
        # contract says scores live in [-1, 1].
        scores = np.clip(scores, -1.0, 1.0)
        entries = sorted(
            ((float(score), int(image_id)) for score, image_id in zip(scores.tolist(), ids)),
            key=lambda entry: (-entry[0], entry[1]),
        )
        if self.exclude_self_tolerance is not None:
            floor = 1.0 - float(self.exclude_self_tolerance)
            entries = [entry for entry in entries if entry[0] < floor]
        return entries

    def rerank(self, vector, image_ids, k: int) -> list[RankedHit]:
        return self.hits_from(self.score(vector, image_ids), k)

    def hits_from(self, entries, k: int) -> list[RankedHit]:
        """Turn scored entries into ``RankedHit``s -- the protocol's tail half.

        Split out so :class:`LSHSearchProvider` can report how many candidates the
        rerank actually saw (C-6's ``candidate_count``) without scoring twice.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数。")
        return [
            RankedHit(rank=rank, image_id=str(image_id),
                      thumbnail_url=self.index.thumbnail_url(image_id),
                      cosine_score=score)
            for rank, (score, image_id) in enumerate(entries[:k], 1)
        ]


# ---------------------------------------------------------------------------
# The provider
# ---------------------------------------------------------------------------

#: Handbook C-6 的滑块取值：0 / 1 / 2。更大的 m 在 rows=10 时会让一次查询的桶
#: 查找涨到 B×(1+m) = 384 次而收益递减，所以 API 层面封顶在这里。
PROBE_LIMIT = 2


class LSHSearchProvider:
    """``SearchProvider`` returning real SimHash candidates and cosine scores.

    ``source="lsh"`` is used for every real answer, including the empty one: zero
    candidates is a successful retrieval with no match, not ``algorithm_pending``
    (that status belongs to the fixture provider and stays untouched).

    Two C-6 extensions, both optional so the ``SearchProvider`` protocol of
    ``interfaces.py`` is unchanged and providers that only implement
    ``search(query, k)`` keep working:

    * ``probe_limit`` announces that ``search`` accepts ``probes=m`` (handbook 7.4
      multi-probe). ``demo/app.py`` only passes the request's ``m`` when the
      provider declares this attribute;
    * the returned ``SearchOutcome`` carries ``candidate_count``: how many
      candidates survived the lookup and entered the rerank (the same quantity
      B-4 reports as ``cand_count``, so the demo and E3 speak about one number).
    """

    def __init__(self, index: LoadedIndex, extractor=None, retriever=None, reranker=None,
                 probe_limit: int = PROBE_LIMIT):
        self.index = index
        self.extractor = extractor if extractor is not None else DeepFeatureExtractor(index)
        self.retriever = (retriever if retriever is not None
                          else SimHashCandidateRetriever(index))
        self.reranker = reranker if reranker is not None else CosineReranker(index)
        self.probe_limit = min(int(probe_limit), int(index.rows))
        self._retrievers: dict[int, object] = {}
        if isinstance(self.retriever, SimHashCandidateRetriever):
            self._retrievers[int(self.retriever.probes)] = self.retriever

    @property
    def version(self) -> str:
        return self.index.version

    def retriever_for(self, probes: int | None):
        """Return the retriever for ``probes``, building it once per m value."""
        if probes is None:
            return self.retriever
        value = int(probes)
        if value < 0 or value > self.probe_limit:
            raise QueryValidationError(
                "invalid_m", f"多探针数 m 必须在 0 到 {self.probe_limit} 之间。")
        cached = self._retrievers.get(value)
        if cached is not None:
            return cached
        if not isinstance(self.retriever, SimHashCandidateRetriever):
            raise QueryValidationError("invalid_m", "当前检索器不支持多探针 m。")
        built = SimHashCandidateRetriever(self.index, probes=value)
        self._retrievers[value] = built
        return built

    def search(self, query: QueryImage, k: int = 10, probes: int | None = None) -> SearchOutcome:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数。")
        if not isinstance(query, QueryImage):
            raise QueryValidationError("invalid_image", "检索输入必须是已解码的图片。")
        vector = np.asarray(self.extractor.extract(query), dtype=np.float32)
        candidates = self.retriever_for(probes).candidates(vector, self.index)
        hits, seen = self._rank(vector, candidates, k)
        return SearchOutcome(status="ready", source="lsh", results=tuple(hits),
                             candidate_count=seen)

    def _rank(self, vector, candidates, k: int):
        """``(hits, candidate_count)``; the count is after the self-match filter."""
        score = getattr(self.reranker, "score", None)
        build = getattr(self.reranker, "hits_from", None)
        if callable(score) and callable(build):
            entries = score(vector, candidates)
            return build(entries, k), len(entries)
        # A reranker that only implements the protocol method: report the size of
        # the candidate list it was handed, which is what the lookup produced.
        return list(self.reranker.rerank(vector, candidates, k)), len(candidates)


# ---------------------------------------------------------------------------
# Serving library thumbnails
# ---------------------------------------------------------------------------


class LshImageCatalog(ResultViewsMixin, ImageCatalog):
    """Fixture catalog plus ``/media/lsh/<id>.jpg`` from the exported mapping.

    ``create_app(catalog=...)`` is the documented extension point for serving a
    different image set, so the LSH thumbnails need no change to ``demo/app.py``'s
    routes: the media route already resolves every filename through
    ``catalog.media_resource``.  Sample queries, duplicate pairs and the media
    index of ``demo/media`` keep working unchanged.

    C-6 adds one more thing here: when a :class:`demo.results_view.ResultsDirectory`
    is supplied, the two result endpoints answer from the offline artifacts
    (E11 clusters, ``results/*.csv``) instead of the frozen manifest.  The
    thumbnails in those payloads resolve through this same catalog, which is why
    the duplicate view needs an exported index.
    """

    def __init__(self, index: LoadedIndex, media_dir=None, results=None):
        super().__init__(media_dir)
        self.lsh_index = index
        self.results = results

    def media_resource(self, filename: str) -> tuple[Path, str] | None:
        path = self.lsh_index.thumbnail_file(filename)
        if path is not None:
            return path, "image/jpeg"
        return super().media_resource(filename)


def build_lsh_provider(index_dir, *, media_dir=None, probes: int = 0,
                       extractor=None, results=None
                       ) -> tuple[LSHSearchProvider, LshImageCatalog]:
    """Open an export directory and return ``(provider, catalog)`` for ``create_app``."""
    index = LoadedIndex(index_dir)
    provider = LSHSearchProvider(
        index, extractor=extractor,
        retriever=SimHashCandidateRetriever(index, probes=probes),
    )
    return provider, LshImageCatalog(index, media_dir, results=results)
