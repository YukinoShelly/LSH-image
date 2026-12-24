"""C-5 acceptance: the served provider must agree with the offline pipeline.

Handbook 902 names this file: *"小索引上与离线 ``query_batch`` 结果一致"*.  The
checks come in two layers:

* **no Spark, no torch** -- the export, the SQLite bucket lookups, the retriever,
  the reranker and the provider run with an injected extractor, so the demo's
  arithmetic can be verified on a laptop;
* **one Spark comparison** -- the same tiny index is queried through
  ``pipeline.query_batch`` and through ``LSHSearchProvider``, and the Top-k ids and
  cosine scores have to match.  That is the only check that can catch a divergence
  between B-4 and the service, which is the point of C-5.
"""

import json
import sqlite3
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config
from demo.app import build_app, create_app
from demo.export_index import (
    BUCKETS_SQLITE,
    INDEX_NPZ,
    META_JSON,
    bucket_table,
    export_index,
)
from demo.providers import FixtureSearchProvider
from demo.providers.interfaces import (
    QueryImage,
    QueryValidationError,
    SearchProvider,
)
from demo.providers.lsh import (
    CosineReranker,
    LSHSearchProvider,
    LoadedIndex,
    LshImageCatalog,
    SimHashCandidateRetriever,
    build_lsh_provider,
)

try:
    import pyspark                                        # noqa: F401
    from common.spark_session import create_context
    PYSPARK_AVAILABLE = True
except ImportError:                                       # pragma: no cover
    PYSPARK_AVAILABLE = False

DIM = 8
IMAGES = 24
BANDS = 4
ROWS = 3
PARTITIONS = 4
TOPK = 5
OFFSET = 10_000_000


# ---------------------------------------------------------------------------
# A tiny synthetic library: white features, whitening params, thumbnails
# ---------------------------------------------------------------------------


def unit_vectors(count=IMAGES, dim=DIM, seed=0):
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((count, dim)).astype(np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def write_white_parquet(path, matrix, offset=OFFSET):
    """Contract 16.2 read-back format: ``id`` and ``vec`` (float32 list)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ids = [offset + index for index in range(matrix.shape[0])]
    pq.write_table(
        pa.table({
            "id": pa.array(ids, pa.int64()),
            "vec": pa.array([row.tolist() for row in matrix], pa.list_(pa.float32())),
        }),
        path,
    )
    return ids


def write_whiten_params(path, dim=DIM, train_rows=17):
    """Contract B-2 layout: ``mu``, ``P``, ``eigenvalues``, ``train_rows``."""
    from features.whiten import Whitening, save_params

    rng = np.random.default_rng(99)
    projection = np.linalg.qr(rng.standard_normal((dim, dim)))[0].astype(np.float32)
    whitening = Whitening(
        mean=np.zeros(dim, dtype=np.float32),
        projection=projection,
        eigenvalues=np.linspace(1.0, 0.1, dim),
        train_rows=train_rows,
    )
    return save_params(path, whitening)


def write_thumbnails(root: Path, ids, *, skip_file=None, skip_map=None):
    """Create ``thumbnails/<id>.jpg`` files and ``thumbnails_map.json``."""
    from PIL import Image

    (root / "thumbnails").mkdir(parents=True, exist_ok=True)
    mapping = {}
    for image_id in ids:
        relative = f"thumbnails/{image_id}.jpg"
        if image_id != skip_map:
            mapping[str(image_id)] = relative
        if image_id != skip_file:
            with Image.new("RGB", (8, 6), (image_id % 251, 90, 160)) as picture:
                picture.save(root / relative, format="JPEG")
    path = root / "thumbnails_map.json"
    path.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    return path


def config_for(root: Path) -> Config:
    """A Config pinned to a temporary tree, so tests never touch ~/data."""
    return Config(
        seed=20240601,
        tier="S",
        tiers={"S": ["holidays"], "M": ["holidays"], "L": ["holidays"]},
        paths={
            "data_root": root / "data",
            "results_root": root / "results",
            "features_dir": root / "data" / "features",
            "figures_dir": root / "figures",
        },
        feature={"model": "dinov2", "whiten_dim": DIM},
        simhash={"bands": BANDS, "rows": ROWS, "multiprobe_m": 0, "family": "simhash"},
        minhash={"hashes": 16, "bands": 4, "rows": 4, "quant": 100},
        mih={"segments": 8},
        index={"partitions": PARTITIONS},
        query={"topk": TOPK, "chunk": 8, "rerank": "broadcast"},
    )


def png_bytes(size=(12, 10), colour=(17, 120, 200)) -> bytes:
    from PIL import Image

    buffer = BytesIO()
    with Image.new("RGB", size, colour) as picture:
        picture.save(buffer, format="PNG")
    return buffer.getvalue()


class FakeExtractor:
    """``FeatureExtractor`` returning a preset vector per query SHA-256.

    Stands in for ``DeepFeatureExtractor`` so the service logic can be tested
    without loading DINOv2 (and without ``torch`` installed).
    """

    def __init__(self, vectors=None, default=None):
        self.vectors = {str(key): np.asarray(value, dtype=np.float32)
                        for key, value in (vectors or {}).items()}
        self.default = None if default is None else np.asarray(default, dtype=np.float32)

    def extract(self, image: QueryImage) -> np.ndarray:
        if image.sha256 in self.vectors:
            return self.vectors[image.sha256]
        if self.default is None:
            raise AssertionError(f"没有为查询图 {image.sha256[:8]} 准备向量")
        return self.default


class ConstantExtractor:
    """Returns one fixed vector for every query image."""

    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def extract(self, image):
        if not isinstance(image, QueryImage):
            raise QueryValidationError("invalid_image", "检索输入必须是已解码的图片。")
        return self.vector


class ExportedFixture(unittest.TestCase):
    """One small export directory, shared read-only by the test classes below."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.matrix = unit_vectors()
        cls.features_path = cls.root / "white_dinov2_s.parquet"
        cls.ids = write_white_parquet(cls.features_path, cls.matrix)
        cls.whiten_path = write_whiten_params(cls.root / "whiten_params.npz")
        cls.map_path = write_thumbnails(cls.root / "data", cls.ids)
        cls.config = config_for(cls.root)
        cls.out_dir = cls.root / "results" / "demo_index_simhash_s"
        cls.report = export_index(
            cls.out_dir, config=cls.config, algo="simhash", tier="S",
            features_path=cls.features_path, whiten_path=cls.whiten_path,
            thumbnails_map=cls.map_path, thumbnails_root=cls.root / "data",
        )
        cls.index = LoadedIndex(cls.out_dir)

    @classmethod
    def tearDownClass(cls):
        cls.index.close()
        cls._tmp.cleanup()

    def query_for(self, row: int) -> QueryImage:
        """A QueryImage whose extracted vector is library row ``row``."""
        return QueryImage.from_bytes(png_bytes(colour=(row, row, row)))

    def extractor_for(self, rows) -> FakeExtractor:
        return FakeExtractor({self.query_for(row).sha256: self.matrix[row] for row in rows})


# ---------------------------------------------------------------------------
# The export itself
# ---------------------------------------------------------------------------


class ExportTest(ExportedFixture):
    def test_three_artifacts_are_written(self):
        for name in (INDEX_NPZ, BUCKETS_SQLITE, META_JSON):
            self.assertTrue((self.out_dir / name).is_file(), f"缺少 {name}")
        self.assertEqual(sorted(self.report["bytes"]),
                         sorted([INDEX_NPZ, BUCKETS_SQLITE, META_JSON]))

    def test_meta_records_parameters_tier_and_version(self):
        meta = json.loads((self.out_dir / META_JSON).read_text(encoding="utf-8"))
        self.assertEqual((meta["algo"], meta["tier"], meta["model"]), ("simhash", "S", "dinov2"))
        self.assertEqual((meta["bands"], meta["rows"], meta["dim"]), (BANDS, ROWS, DIM))
        self.assertEqual(meta["signature_bits"], BANDS * ROWS)
        self.assertEqual(meta["images"], IMAGES)
        self.assertEqual(meta["bucket_pairs"], IMAGES * BANDS)
        self.assertEqual(meta["thumbnails"], IMAGES)
        self.assertTrue(meta["version"].startswith(f"simhash-b{BANDS}-r{ROWS}-dinov2-s-n{IMAGES}-"))
        self.assertIn(meta["digest"], meta["version"])

    def test_index_npz_carries_hyperplanes_whitening_and_library(self):
        with np.load(self.out_dir / INDEX_NPZ) as data:
            self.assertEqual(data["W"].shape, (DIM, BANDS * ROWS))
            self.assertEqual(data["W"].dtype, np.float64)
            self.assertEqual(data["mu"].shape, (DIM,))
            self.assertEqual(data["P"].shape, (DIM, DIM))
            self.assertEqual(data["train_rows"].tolist(), [17])
            self.assertEqual(data["db_ids"].tolist(), self.ids)
            self.assertEqual(data["db_vectors"].shape, (IMAGES, DIM))
            norms = np.linalg.norm(data["db_vectors"], axis=1)
            self.assertTrue(np.allclose(norms, 1.0, atol=1e-5))

    def test_hyperplanes_come_from_the_derived_seed(self):
        """The demo and B-3 must draw the same planes, not merely similar ones."""
        from lsh.simhash import make_hyperplanes
        from pipeline.build_index import params_from_config

        params = params_from_config(self.config, "simhash")
        expected = make_hyperplanes(DIM, params.bands, params.rows, params.seed)
        with np.load(self.out_dir / INDEX_NPZ) as data:
            self.assertTrue(np.array_equal(data["W"], expected))

    def test_every_image_sits_in_every_one_of_its_own_buckets(self):
        from lsh.banding import band_keys
        from lsh.simhash import sign_batch

        with np.load(self.out_dir / INDEX_NPZ) as data:
            hyperplanes = data["W"]
        codes = sign_batch(self.matrix.astype(np.float64), hyperplanes, BANDS, ROWS)
        keys = band_keys(codes, ROWS)
        connection = sqlite3.connect(self.out_dir / BUCKETS_SQLITE)
        try:
            stored = dict(connection.execute("SELECT band_key, ids FROM buckets"))
        finally:
            connection.close()
        self.assertEqual(len(stored), self.report["buckets"])
        for row, image_id in enumerate(self.ids):
            for key in keys[row]:
                with self.subTest(image_id=image_id, key=int(key)):
                    members = np.frombuffer(stored[int(key)], dtype="<i8").tolist()
                    self.assertIn(int(image_id), members)
                    self.assertEqual(members, sorted(members))

    def test_bucket_sizes_in_meta_match_the_table(self):
        connection = sqlite3.connect(self.out_dir / BUCKETS_SQLITE)
        try:
            rows = list(connection.execute("SELECT band_key, size, ids FROM buckets"))
        finally:
            connection.close()
        sizes = [int(size) for _, size, _ in rows]
        self.assertEqual(len(sizes), self.report["buckets"])
        self.assertEqual(max(sizes), self.report["max_bucket"])
        self.assertEqual(sum(sizes), self.report["bucket_pairs"])
        self.assertAlmostEqual(round(float(np.mean(sizes)), 2), self.report["mean_bucket"])
        for _, size, blob in rows:
            self.assertEqual(len(blob), 8 * int(size))

    def test_thumbnail_table_registers_every_library_id(self):
        connection = sqlite3.connect(self.out_dir / BUCKETS_SQLITE)
        try:
            rows = dict(connection.execute("SELECT id, thumbnail FROM images"))
            meta = dict(connection.execute("SELECT key, value FROM meta"))
        finally:
            connection.close()
        self.assertEqual(sorted(rows), sorted(self.ids))
        self.assertEqual(rows[self.ids[0]], f"thumbnails/{self.ids[0]}.jpg")
        self.assertEqual(json.loads(meta["version"]), self.report["version"])
        self.assertEqual(json.loads(meta["thumbnails_root"]),
                         str((self.root / "data").resolve()))

    def test_bucket_table_groups_keys_without_losing_a_pair(self):
        keys = np.array([[1, 2], [1, 3], [2, 5]], dtype=np.int64)
        table = bucket_table(keys, [7, 8, 9])
        grouped = {
            int(key): table["postings"][start:start + count].tolist()
            for key, start, count in zip(table["keys"].tolist(), table["starts"].tolist(),
                                         table["counts"].tolist())
        }
        self.assertEqual(grouped, {1: [7, 8], 2: [7, 9], 3: [8], 5: [9]})
        self.assertEqual(int(table["postings"].size), int(keys.size))

    def test_bucket_table_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            bucket_table(np.zeros((0, 4), dtype=np.int64), [])
        with self.assertRaises(ValueError):
            bucket_table(np.zeros((3, 4), dtype=np.int64), [1, 2])

    def test_re_export_is_stable(self):
        second = export_index(
            self.root / "results" / "demo_index_again", config=self.config, algo="simhash",
            tier="S", features_path=self.features_path, whiten_path=self.whiten_path,
            thumbnails_map=self.map_path, thumbnails_root=self.root / "data",
        )
        for field in ("version", "digest", "buckets", "bucket_pairs", "max_bucket", "mean_bucket"):
            with self.subTest(field=field):
                self.assertEqual(second[field], self.report[field])

    def test_other_families_are_refused(self):
        with self.assertRaises(SystemExit) as caught:
            export_index(
                self.root / "results" / "nope", config=self.config, algo="minhash",
                tier="S", features_path=self.features_path, whiten_path=self.whiten_path,
                thumbnails_map=self.map_path, thumbnails_root=self.root / "data",
            )
        self.assertIn("SimHashCandidateRetriever", str(caught.exception))

    def test_missing_thumbnail_mapping_is_an_error(self):
        data_root = self.root / "data_short_map"
        ids = [OFFSET + index for index in range(4)]
        write_thumbnails(data_root, ids, skip_map=ids[2])
        features = self.root / "white_short.parquet"
        write_white_parquet(features, self.matrix[:4], offset=OFFSET)
        with self.assertRaises(SystemExit) as caught:
            export_index(
                self.root / "results" / "short", config=self.config, algo="simhash", tier="S",
                features_path=features, whiten_path=self.whiten_path,
                thumbnails_map=data_root / "thumbnails_map.json", thumbnails_root=data_root,
            )
        self.assertIn("缩略图映射缺", str(caught.exception))

    def test_missing_thumbnail_file_is_an_error(self):
        data_root = self.root / "data_short_file"
        ids = [OFFSET + index for index in range(4)]
        write_thumbnails(data_root, ids, skip_file=ids[1])
        features = self.root / "white_short_file.parquet"
        write_white_parquet(features, self.matrix[:4], offset=OFFSET)
        with self.assertRaises(SystemExit) as caught:
            export_index(
                self.root / "results" / "short_file", config=self.config, algo="simhash",
                tier="S", features_path=features, whiten_path=self.whiten_path,
                thumbnails_map=data_root / "thumbnails_map.json", thumbnails_root=data_root,
            )
        self.assertIn("缩略图文件缺", str(caught.exception))

    def test_feature_and_whitening_dimension_mismatch_is_an_error(self):
        wide = self.root / "white_wide.parquet"
        write_white_parquet(wide, unit_vectors(IMAGES, DIM + 4), offset=OFFSET)
        with self.assertRaises(SystemExit) as caught:
            export_index(
                self.root / "results" / "wide", config=self.config, algo="simhash", tier="S",
                features_path=wide, whiten_path=self.whiten_path,
                thumbnails_map=self.map_path, thumbnails_root=self.root / "data",
            )
        self.assertIn("不是同一次运行", str(caught.exception))


# ---------------------------------------------------------------------------
# LoadedIndex
# ---------------------------------------------------------------------------


class LoadedIndexTest(ExportedFixture):
    def test_version_identifies_parameters_and_tier(self):
        version = self.index.version
        self.assertEqual(version, self.report["version"])
        self.assertIn(f"b{BANDS}", version)
        self.assertIn(f"r{ROWS}", version)
        self.assertIn("-s-", version)
        self.assertEqual(self.index.images, IMAGES)

    def test_lookup_of_an_unused_key_is_empty(self):
        """Keys outside the exported band range are absent, not errors."""
        outside = (BANDS << ROWS) | 0
        self.assertEqual(self.index.lookup([outside]), [])
        self.assertEqual(self.index.lookup([outside, outside + 1]), [])
        self.assertEqual(self.index.lookup([]), [])
        connection = sqlite3.connect(self.out_dir / BUCKETS_SQLITE)
        try:
            occupied = {row[0] for row in connection.execute("SELECT band_key FROM buckets")}
        finally:
            connection.close()
        empty = sorted(set(range(BANDS * (1 << ROWS))) - occupied)
        if empty:
            self.assertEqual(self.index.lookup([empty[0]]), [])

    def test_lookup_is_chunked_without_dropping_keys(self):
        keys = list(range(BANDS * (1 << ROWS)))
        self.assertEqual(self.index.lookup(keys[:400] + keys[400:]), self.index.lookup(keys))
        many = self.index.lookup(keys)
        self.assertEqual(many, sorted(set(many)))
        self.assertEqual(many, sorted(int(image_id) for image_id in self.ids))

    def test_vectors_for_unknown_id_is_an_error(self):
        with self.assertRaises(KeyError):
            self.index.vectors_for([self.ids[0], 12345])

    def test_vectors_for_keeps_the_requested_order(self):
        matrix = self.index.vectors_for([self.ids[3], self.ids[1]])
        self.assertTrue(np.allclose(matrix[0], self.matrix[3]))
        self.assertTrue(np.allclose(matrix[1], self.matrix[1]))

    def test_thumbnail_url_and_file(self):
        self.assertEqual(self.index.thumbnail_url(self.ids[0]), f"/media/lsh/{self.ids[0]}.jpg")
        path = self.index.thumbnail_file(f"lsh/{self.ids[0]}.jpg")
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())

    def test_thumbnail_resolution_rejects_escaping_and_unknown_names(self):
        for name in ("lsh/../../etc/passwd", "lsh/12345.jpg", f"lsh/{self.ids[0]}.png",
                     "ref-02.png", "lsh/notanumber.jpg", "lsh/", "", None):
            with self.subTest(name=name):
                self.assertIsNone(self.index.thumbnail_file(name))

    def test_whitening_round_trips_the_contract_parameters(self):
        whitening = self.index.whitening()
        self.assertEqual(whitening.input_dim, DIM)
        self.assertEqual(whitening.output_dim, DIM)
        self.assertEqual(whitening.train_rows, 17)

    def test_a_directory_without_meta_is_not_an_export(self):
        with self.assertRaises(FileNotFoundError):
            LoadedIndex(self.root)


# ---------------------------------------------------------------------------
# Retriever and reranker
# ---------------------------------------------------------------------------


class RetrieverTest(ExportedFixture):
    def test_probe_keys_count_follows_multi_probe(self):
        vector = self.matrix[0]
        for probes in (0, 1, 2):
            retriever = SimHashCandidateRetriever(self.index, probes=probes)
            with self.subTest(probes=probes):
                self.assertEqual(len(retriever.probe_keys(vector)), BANDS * (1 + probes))

    def test_multi_probe_is_a_superset_of_zero_probe(self):
        base = SimHashCandidateRetriever(self.index, probes=0)
        one = SimHashCandidateRetriever(self.index, probes=1)
        for row in range(IMAGES):
            vector = self.matrix[row]
            plain, probed = set(base.candidates(vector)), set(one.candidates(vector))
            with self.subTest(row=row):
                self.assertTrue(plain <= probed)
                self.assertIn(str(self.ids[row]), plain)

    def test_probe_count_outside_the_band_width_is_refused(self):
        with self.assertRaises(ValueError):
            SimHashCandidateRetriever(self.index, probes=ROWS + 1)
        with self.assertRaises(ValueError):
            SimHashCandidateRetriever(self.index, probes=-1)

    def test_candidates_are_sorted_strings_without_duplicates(self):
        candidates = SimHashCandidateRetriever(self.index).candidates(self.matrix[0])
        self.assertTrue(all(isinstance(value, str) for value in candidates))
        self.assertEqual(candidates, sorted(candidates, key=int))
        self.assertEqual(len(candidates), len(set(candidates)))

    def test_a_wrong_width_vector_is_refused(self):
        with self.assertRaises(ValueError):
            SimHashCandidateRetriever(self.index).candidates(np.zeros(DIM + 1, np.float32))

    def test_retriever_refuses_to_be_pointed_at_another_index(self):
        retriever = SimHashCandidateRetriever(self.index)

        class Other:
            pass

        with self.assertRaises(ValueError):
            retriever.candidates(self.matrix[0], Other())


class StubIndex:
    """Two identical unit vectors -- the deterministic tie case."""

    dim = 2

    def vectors_for(self, image_ids):
        rows = [int(value) for value in image_ids]
        base = np.array([1.0, 1.0], dtype=np.float32) / np.float32(np.sqrt(2.0))
        return np.tile(base, (len(rows), 1)).astype(np.float32)

    def thumbnail_url(self, image_id):
        return f"/media/lsh/{int(image_id)}.jpg"


class RerankerTest(ExportedFixture):
    def setUp(self):
        self.reranker = CosineReranker(self.index)
        self.keep = CosineReranker(self.index, exclude_self_tolerance=None)

    def test_ranks_are_contiguous_and_scores_sorted_within_range(self):
        hits = self.reranker.rerank(self.matrix[0], [str(i) for i in self.ids], TOPK)
        self.assertEqual([hit.rank for hit in hits], [1, 2, 3, 4, 5])
        scores = [hit.cosine_score for hit in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for hit in hits:
            self.assertGreaterEqual(hit.cosine_score, -1.0)
            self.assertLessEqual(hit.cosine_score, 1.0)
            self.assertEqual(hit.thumbnail_url, f"/media/lsh/{hit.image_id}.jpg")
            self.assertIsInstance(hit.image_id, str)

    def test_no_candidates_yields_no_hits(self):
        self.assertEqual(self.reranker.rerank(self.matrix[0], [], TOPK), [])

    def test_the_query_image_is_not_its_own_hit(self):
        """Handbook 9.2: ``ranked_ids`` never contains the query itself."""
        query = self.matrix[3]
        hits = self.reranker.rerank(query, [str(i) for i in self.ids], TOPK)
        self.assertNotIn(str(self.ids[3]), [hit.image_id for hit in hits])
        self.assertTrue(all(hit.cosine_score < 1.0 for hit in hits))
        kept = self.keep.rerank(query, [str(i) for i in self.ids], TOPK)
        self.assertEqual(kept[0].image_id, str(self.ids[3]))
        self.assertAlmostEqual(kept[0].cosine_score, 1.0, places=6)

    def test_a_near_duplicate_is_still_competing(self):
        """Only numerical identity is dropped -- a 0.99 neighbour must stay."""
        query = self.matrix[0]
        near = (query * np.float32(0.9) + np.float32(0.1) * self.matrix[1]).astype(np.float32)
        near = near / np.linalg.norm(near)
        hits = self.reranker.rerank(near, [str(self.ids[0])], 1)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].cosine_score, float(near @ query), places=5)
        self.assertLess(hits[0].cosine_score, 1.0 - 1e-5)

    def test_ties_break_on_ascending_image_id(self):
        """Offline ``select_top`` breaks ties on id; the demo must agree."""
        reranker = CosineReranker(StubIndex())
        query = np.array([1.0, 0.0], dtype=np.float32)
        entries = reranker.score(query, ["3", "1", "2"])
        self.assertEqual([image_id for _, image_id in entries], [1, 2, 3])
        hits = reranker.rerank(query, ["3", "1", "2"], 2)
        self.assertEqual([(hit.rank, hit.image_id) for hit in hits], [(1, "1"), (2, "2")])

    def test_a_non_finite_score_is_an_error(self):
        class Broken:
            dim = 2

            def vectors_for(self, image_ids):
                return np.full((len(list(image_ids)), 2), np.nan, dtype=np.float32)

        with self.assertRaises(ValueError):
            CosineReranker(Broken()).score(np.ones(2, np.float32), ["1"])

    def test_k_must_be_a_positive_integer(self):
        for bad in (0, -3, True, "5", 2.5):
            with self.subTest(k=bad):
                with self.assertRaises(QueryValidationError):
                    self.reranker.rerank(self.matrix[0], [str(self.ids[0])], bad)


# ---------------------------------------------------------------------------
# The provider
# ---------------------------------------------------------------------------


class ProviderTest(ExportedFixture):
    def build(self, rows, probes=0):
        return LSHSearchProvider(
            self.index, extractor=self.extractor_for(rows),
            retriever=SimHashCandidateRetriever(self.index, probes=probes),
        )

    def test_provider_satisfies_the_search_protocol(self):
        provider = self.build([0])
        self.assertIsInstance(provider, SearchProvider)
        self.assertEqual(provider.version, self.report["version"])

    def test_search_returns_ready_lsh_with_real_scores(self):
        outcome = self.build([0]).search(self.query_for(0), TOPK)
        self.assertEqual((outcome.status, outcome.source), ("ready", "lsh"))
        self.assertTrue(outcome.results, "图库非空时必须返回命中")
        self.assertLessEqual(len(outcome.results), TOPK)
        for hit in outcome.results:
            self.assertIsInstance(hit.cosine_score, float)
            self.assertGreaterEqual(hit.cosine_score, -1.0)
            self.assertLessEqual(hit.cosine_score, 1.0)
        self.assertEqual([hit.rank for hit in outcome.results],
                         list(range(1, len(outcome.results) + 1)))

    def test_k_truncates_the_ranked_list(self):
        provider = self.build([0])
        for k in (1, 2, 4):
            with self.subTest(k=k):
                self.assertEqual(len(provider.search(self.query_for(0), k).results), k)

    def test_no_candidates_is_a_successful_empty_result(self):
        """Zero candidates is ``ready``, never ``algorithm_pending``."""

        class EmptyRetriever:
            def candidates(self, vector, index=None):
                return []

        provider = LSHSearchProvider(
            self.index, extractor=self.extractor_for([0]), retriever=EmptyRetriever(),
        )
        outcome = provider.search(self.query_for(0), TOPK)
        self.assertEqual((outcome.status, outcome.source), ("ready", "lsh"))
        self.assertEqual(outcome.results, ())
        self.assertEqual(outcome.to_dict("req-1")["results"], [])

    def test_invalid_inputs_are_rejected_like_the_fixture_provider(self):
        provider = self.build([0])
        with self.assertRaises(QueryValidationError):
            provider.search(self.query_for(0), 0)
        with self.assertRaises(QueryValidationError):
            provider.search("not an image", TOPK)

    def test_multi_probe_widens_the_candidate_set(self):
        plain = self.build([0], probes=0).search(self.query_for(0), IMAGES)
        probed = self.build([0], probes=1).search(self.query_for(0), IMAGES)
        self.assertLessEqual({hit.image_id for hit in plain.results},
                             {hit.image_id for hit in probed.results})

    def test_serialised_outcome_matches_the_api_contract(self):
        payload = self.build([0]).search(self.query_for(0), 3).to_dict("req-1")
        # C-6 adds the optional candidate_count; the four contract keys stay.
        self.assertEqual(set(payload), {"request_id", "status", "source", "results",
                                        "candidate_count"})
        self.assertEqual((payload["status"], payload["source"]), ("ready", "lsh"))
        self.assertIsInstance(payload["candidate_count"], int)
        for hit in payload["results"]:
            self.assertEqual(set(hit), {"rank", "image_id", "thumbnail_url", "cosine_score"})
            self.assertIsInstance(hit["cosine_score"], float)


# ---------------------------------------------------------------------------
# Through the Flask app
# ---------------------------------------------------------------------------


class HttpTest(ExportedFixture):
    def setUp(self):
        provider, catalog = build_lsh_provider(
            self.out_dir, probes=0, extractor=ConstantExtractor(self.matrix[0]),
        )
        self.addCleanup(catalog.lsh_index.close)
        self.assertIsInstance(catalog, LshImageCatalog)
        self.app = create_app(provider=provider, catalog=catalog)
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def upload(self, k=str(TOPK), colour=(17, 120, 200)):
        with self.assertLogs(self.app.logger, level="INFO"):
            response = self.client.post(
                "/api/search",
                data={"image": (BytesIO(png_bytes(colour=colour)), "query.png"), "k": k},
                content_type="multipart/form-data",
            )
        self.addCleanup(response.close)
        return response

    def test_upload_returns_real_top_k_and_scores(self):
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual((body["status"], body["source"]), ("ready", "lsh"))
        self.assertEqual([hit["rank"] for hit in body["results"]],
                         list(range(1, len(body["results"]) + 1)))
        self.assertEqual(len(body["results"]), TOPK)
        for hit in body["results"]:
            self.assertIsInstance(hit["cosine_score"], float)
            self.assertRegex(hit["thumbnail_url"], r"^/media/lsh/\d+\.jpg$")

    def test_the_same_upload_twice_gives_the_same_ranking(self):
        first = [hit["image_id"] for hit in self.upload().get_json()["results"]]
        second = [hit["image_id"] for hit in self.upload(colour=(17, 120, 200))
                  .get_json()["results"]]
        self.assertEqual(first, second)

    def test_returned_thumbnail_urls_are_served(self):
        for hit in self.upload(k="3").get_json()["results"]:
            with self.subTest(url=hit["thumbnail_url"]):
                media = self.client.get(hit["thumbnail_url"])
                self.addCleanup(media.close)
                self.assertEqual(media.status_code, 200)
                self.assertEqual(media.mimetype, "image/jpeg")
                self.assertTrue(media.get_data().startswith(b"\xff\xd8"))

    def test_unknown_thumbnail_url_is_a_404(self):
        response = self.client.get("/media/lsh/999999.jpg")
        self.addCleanup(response.close)
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["error"]["code"], "not_found")

    def test_invalid_k_is_still_a_400_with_the_same_error_code(self):
        response = self.upload(k="0")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "invalid_k")

    def test_fixture_samples_and_read_views_keep_working(self):
        """Swapping the provider must not disturb the catalog's own routes."""
        examples = self.client.get("/api/examples")
        self.addCleanup(examples.close)
        self.assertEqual(examples.get_json()["source"], "fixture")
        duplicates = self.client.get("/api/duplicates")
        self.addCleanup(duplicates.close)
        self.assertEqual(len(duplicates.get_json()["pairs"]), 1)
        sample = self.client.get("/media/ref-02.png")
        self.addCleanup(sample.close)
        self.assertEqual(sample.status_code, 200)

    def test_default_app_is_still_the_fixture_provider(self):
        default = build_app("fixture")
        self.assertIsInstance(default.extensions["search_provider"], FixtureSearchProvider)

    def test_lsh_needs_an_index_directory(self):
        with self.assertRaises(SystemExit):
            build_app("lsh", None)

    def test_unknown_provider_name_is_refused(self):
        with self.assertRaises(SystemExit):
            build_app("nope", self.out_dir)


# ---------------------------------------------------------------------------
# Parity with the offline pipeline (needs Spark)
# ---------------------------------------------------------------------------


@unittest.skipUnless(PYSPARK_AVAILABLE, "需要 pyspark 才能与离线 query_batch 对比")
class OfflineParityTest(ExportedFixture):
    """The served Top-k must equal B-4's Top-k for the same index and query."""

    QUERY_ROWS = (0, 7, 11)

    @classmethod
    def setUpClass(cls):
        from pipeline.query_batch import query_batch

        super().setUpClass()
        cls.context = create_context(cls.config, master=f"local[{PARTITIONS}]")
        cls.offline = query_batch(
            cls.context, cls.config, "simhash", "S", probe_count=0, topk=TOPK,
            rerank="broadcast", query_ids=[cls.ids[row] for row in cls.QUERY_ROWS],
            features_path=cls.features_path, partitions=PARTITIONS,
        )
        cls.by_qid = {int(row["qid"]): row for row in cls.offline.rows}

    @classmethod
    def tearDownClass(cls):
        cls.context.stop()
        super().tearDownClass()

    def test_top_k_ids_and_scores_match_offline_query_batch(self):
        for row in self.QUERY_ROWS:
            image_id = self.ids[row]
            provider = LSHSearchProvider(
                self.index, extractor=FakeExtractor({self.query_for(row).sha256: self.matrix[row]}),
            )
            outcome = provider.search(self.query_for(row), TOPK)
            expected = self.by_qid[int(image_id)]
            with self.subTest(qid=image_id):
                self.assertEqual([int(hit.image_id) for hit in outcome.results],
                                 expected["topk_ids"])
                self.assertEqual(len(outcome.results), len(expected["topk_scores"]))
                for hit, want in zip(outcome.results, expected["topk_scores"]):
                    self.assertAlmostEqual(hit.cosine_score, float(want), places=5)

    def test_candidate_set_matches_the_offline_retrieval(self):
        """Same buckets, same distinct set -- proves the export *is* B-3's index."""
        from pipeline.build_index import build_index, params_from_config
        from pipeline.query_batch import build_query_rdd, candidate_pairs, query_key_rdd

        params = params_from_config(self.config, "simhash")
        built = build_index(
            self.context, self.config, "simhash", "S", params=params,
            features_path=self.features_path, with_stats=False, partitions=PARTITIONS,
        )
        queries = build_query_rdd(
            self.context, self.config, "S", [self.ids[0]], algo="simhash",
            features_path=self.features_path,
        )
        pairs = candidate_pairs(
            built.index, query_key_rdd(queries, params, 0), built.partitions,
        ).collect()
        offline = sorted(str(image_id) for _, image_id in pairs)
        served = SimHashCandidateRetriever(self.index, probes=0).candidates(self.matrix[0])
        # The retriever is a pure candidate generator: B-4 drops the query itself
        # in ``candidate_pairs``, the provider drops it in the reranker.
        self.assertIn(str(self.ids[0]), served)
        self.assertEqual([value for value in served if value != str(self.ids[0])], offline)

    def test_export_holds_exactly_the_pairs_b3_built(self):
        from pipeline.build_index import build_index, params_from_config

        params = params_from_config(self.config, "simhash")
        built = build_index(
            self.context, self.config, "simhash", "S", params=params,
            features_path=self.features_path, with_stats=False, partitions=PARTITIONS,
        )
        expected = {(int(key), int(image_id)) for key, image_id in built.index.collect()}
        connection = sqlite3.connect(self.out_dir / BUCKETS_SQLITE)
        try:
            exported = set()
            for key, size, blob in connection.execute("SELECT band_key, size, ids FROM buckets"):
                members = np.frombuffer(blob, dtype="<i8").tolist()
                self.assertEqual(len(members), int(size))
                exported.update((int(key), int(image_id)) for image_id in members)
        finally:
            connection.close()
        self.assertEqual(exported, expected)


if __name__ == "__main__":
    unittest.main()
