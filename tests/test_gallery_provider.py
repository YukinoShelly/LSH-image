"""C-5/C-6. Compare online retrieval at each probe setting to the Spark batch job."""
from contextlib import closing
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from common.config import load_config
from demo.app import create_app
from demo.export_gallery import export_index
from demo.providers.interfaces import QueryImage, QueryValidationError
from demo.providers.gallery import IndexCatalog, LoadedIndex, LSHSearchProvider
from features.extract import build_model, extract_rows
from features.whiten import Whitening, save_params, save_white_parquet
from pipeline.build_index import IndexParams, build_index
from pipeline.query_batch import query_batch


class LSHProviderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pack = self.root / "index"
        self.features = self.root / "white.parquet"
        self.params = IndexParams("simhash", seed=17, bands=6, rows=4)
        self.ids = list(range(100, 118))
        self.blobs = {}
        mapping = {}
        rng = np.random.default_rng(42)
        for image_id in self.ids:
            color = tuple(map(int, rng.integers(10, 245, size=3)))
            image = Image.new("RGB", (48, 64), color)
            out = BytesIO()
            image.save(out, "JPEG")
            self.blobs[image_id] = out.getvalue()
            mapping[str(image_id)] = f"{image_id}.jpg"
            image.resize((12, 16)).save(self.root / f"{image_id}.jpg")
        (self.root / "thumbnails_map.json").write_text(json.dumps(mapping))
        parquet = self.root / "parquet" / "holidays"
        parquet.mkdir(parents=True)
        (parquet.parent / "manifest.json").write_text("{}")
        pq.write_table(pa.table({"id": self.ids, "bytes": list(self.blobs.values())}),
                       parquet / "part-000.parquet")
        spec = build_model("test")  # No network or pretrained weights during tests.
        raw = extract_rows(self.blobs.items(), spec, [32])
        whitening = Whitening(np.full(6, 0.1, dtype=np.float32),
                              np.eye(6, 3, dtype=np.float32), np.ones(3), 18)
        vectors = whitening.transform(np.stack([x for _, x in raw]))
        save_params(self.root / "params.npz", whitening)
        save_white_parquet(self.features, self.ids, vectors)
        self.options = dict(features=self.features, whitening=self.root / "params.npz",
                            data_root=self.root, params=self.params, tier="TEST", model=spec.name,
                            sizes=[32], probes=2, examples=[102, 100], weight_version=spec.weight_version)
        export_index(self.pack, **self.options)
        self.index = LoadedIndex(self.pack)
        self.provider = LSHSearchProvider(self.index)
        self.catalog = IndexCatalog(self.index)
        self.client = create_app(provider=self.provider, catalog=self.catalog).test_client()

    def test_example_and_upload_match_and_media_is_registered(self):
        examples = self.client.get("/api/examples").get_json()
        self.assertEqual(examples["source"], "lsh")
        self.assertEqual([item["image_id"] for item in examples["examples"]], ["102", "100"])
        blob = self.client.get(examples["examples"][0]["thumbnail_url"]).data
        self.assertEqual(blob, self.blobs[102])
        by_id, by_file = [self.client.post("/api/search", content_type="multipart/form-data",
                                            data={**fields, "k": "5"}).get_json()
                          for fields in ({"image_id": "102", "m": "2"},
                                         {"image": (BytesIO(blob), "x.jpg"), "m": "2"})]
        self.assertEqual((by_id["status"], by_id["source"]), ("ready", "lsh"))
        self.assertNotEqual(by_id["request_id"], by_file["request_id"])
        hits = by_id["results"]
        self.assertEqual(hits, by_file["results"])
        self.assertEqual([item["rank"] for item in hits], list(range(1, 6)))
        self.assertNotIn("102", [item["image_id"] for item in hits])
        scores = [item["cosine_score"] for item in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(-1 <= score <= 1 for score in scores))
        for hit in hits:
            self.assertEqual(self.client.get(hit["thumbnail_url"]).mimetype, "image/jpeg")
        self.assertEqual(self.client.get("/media/index/999.jpg").status_code, 404)
        self.assertEqual(self.client.get("/media/examples/101.jpg").status_code, 404)
        self.assertIsNone(self.catalog.media_resource("index/../index.npz"))
        with self.assertRaises(QueryValidationError):
            self.catalog.query_from_id("101")

    def test_other_uploads_exclude_self_and_invalid_k_is_rejected(self):
        query = QueryImage.from_bytes(self.blobs[103])
        self.assertEqual(self.index.exact_ids(query), {"103"})
        self.assertNotIn("103", [hit.image_id for hit in self.provider.search(query).results])
        for k in (True, 0, -1, 1.5):
            with self.assertRaises(QueryValidationError):
                self.provider.search(query, k)

    def test_empty_candidates_and_score_ties(self):
        query = self.catalog.query_from_id("102")
        self.provider.retriever.candidates = lambda vector, index, *, m: []
        outcome = self.provider.search(query)
        self.assertEqual((outcome.status, outcome.source, outcome.results), ("ready", "lsh", ()))
        self.assertEqual(outcome.to_dict("empty")["candidate_count"], 0)
        self.index.vectors[1] = self.index.vectors[0]
        hits = self.provider.reranker.rerank(self.index.vectors[0], ["101", "100"], 2)
        self.assertEqual([hit.image_id for hit in hits], ["100", "101"])

    def test_probe_count_is_per_request_and_independent_of_topk(self):
        def post(**fields):
            response = self.client.post("/api/search", content_type="multipart/form-data",
                                        data={"image_id": "102", **fields})
            self.assertEqual(response.status_code, 200)
            return response.get_json()

        self.assertIn(b'id="probeSlider"', self.client.get("/").data)
        counts = []
        for m in ("0", "1", "2"):
            full = post(m=m, k="30")
            one = post(m=m, k="1")
            self.assertEqual(full["candidate_count"], len(full["results"]))
            self.assertEqual(one["candidate_count"], full["candidate_count"])
            self.assertEqual(one["results"], full["results"][:1])
            self.assertNotIn("recall_at_100", full)
            counts.append(full["candidate_count"])
        self.assertEqual(counts, sorted(counts))
        self.assertLess(counts[0], counts[2])
        self.assertEqual(post()["candidate_count"], counts[0])
        self.assertEqual(self.index.probes, 2)
        query = self.catalog.query_from_id("102")
        for m in (True, -1, 3, 1.5, "2"):
            with self.assertRaises(QueryValidationError):
                self.provider.search(query, m=m)

    def test_recall_uses_all_candidates_not_just_displayed_hits(self):
        self.provider.measure_recall = True
        query = self.catalog.query_from_id("102")
        self.assertIsNone(self.provider.search(query, m=0).recall_at_100)
        # All vectors tie. Numeric ID breaks ties, and the query itself must be masked.
        self.index.ids = np.arange(100, 202)
        self.index.positions = {int(i): n for n, i in enumerate(self.index.ids)}
        self.index.vectors = np.tile(self.index.vectors[0], (102, 1))
        self.provider.retriever.candidates = lambda vector, index, *, m: ["100", "102", "200", "201"]
        outcome = self.provider.search(query, k=1, m=1)
        self.assertEqual(len(outcome.results), 1)
        self.assertEqual(outcome.candidate_count, 3)
        self.assertEqual(outcome.to_dict("recall")["recall_at_100"], 0.02)

    def test_bad_index_is_an_error_and_export_does_not_overwrite(self):
        with self.assertRaises(FileExistsError):
            export_index(self.pack, **self.options)
        with closing(sqlite3.connect(self.pack / "index.sqlite3")) as db, db:
            db.execute("DELETE FROM buckets WHERE id=100")
        with self.assertRaisesRegex(ValueError, "索引缺少"):
            LoadedIndex(self.pack)
        (self.pack / "index.npz").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "不匹配"):
            LoadedIndex(self.pack)

    def test_mismatched_bucket_parquet_is_not_published(self):
        bad = self.root / "bad.parquet"
        pq.write_table(pa.table({"band_key": [0], "id": [999]}), bad)
        with self.assertRaisesRegex(ValueError, "桶表与特征"):
            export_index(self.root / "bad", buckets=bad, **self.options)
        self.assertFalse((self.root / "bad").exists())

    @unittest.skipUnless(find_spec("pyspark"), "需要 PySpark 对照 B-3、B-4")
    def test_exported_spark_buckets_and_online_search_match_query_batch(self):
        from common.spark_session import create_context

        cfg = load_config()
        cfg = replace(cfg, paths={**cfg.paths, "results_root": self.root / "results"})
        sc = create_context(master="local[2]", spark_conf={"ui": False},
                            overrides={"spark.ui.showConsoleProgress": "false"})
        self.addCleanup(sc.stop)
        index = build_index(sc, config=cfg, params=self.params, features_path=self.features,
                            partitions=2, save_index=True, with_stats=False)
        target = self.root / "from_spark"
        export_index(target, buckets=index.index_path, **self.options)
        imported = LSHSearchProvider(LoadedIndex(target))
        for m in (0, 1, 2):
            rows = query_batch(sc, config=cfg, index_result=index, params=self.params,
                               features_path=self.features, query_ids=[100, 102, 103], topk=5,
                               probe_count=m, partitions=2).rows
            for row in rows:
                query = QueryImage.from_bytes(self.blobs[row["qid"]])
                for provider in (imported, self.provider):
                    outcome = provider.search(query, k=5, m=m)
                    self.assertEqual(outcome.candidate_count, row["cand_count"])
                    self.assertEqual([int(hit.image_id) for hit in outcome.results], row["topk_ids"])
                    np.testing.assert_allclose([hit.cosine_score for hit in outcome.results],
                                               row["topk_scores"], atol=1e-5)


if __name__ == "__main__":
    unittest.main()
