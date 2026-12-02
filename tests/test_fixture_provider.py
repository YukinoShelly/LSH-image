"""Verify image decoding and the replaceable service's observable contract."""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.providers import FixtureSearchProvider, QueryImage, QueryValidationError


EXPECTED_IDS = ["ref-02", "ref-05", "ref-08", "ref-03", "ref-09", "ref-01"]


def image_bytes(format_name="PNG"):
    buffer = BytesIO()
    Image.new("RGB", (17, 11), (51, 107, 193)).save(buffer, format=format_name)
    return buffer.getvalue()


class FixtureProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "demo/media/manifest.json").read_text(encoding="utf-8"))
        cls.images = {record["image_id"]: record for record in cls.manifest["images"]}

    def setUp(self):
        self.provider = FixtureSearchProvider()

    def uploaded_fixture(self, image_id):
        filename = self.images[image_id]["filename"]
        return QueryImage.from_bytes((ROOT / "demo/media" / filename).read_bytes())

    def test_id_and_same_uploaded_file_return_the_same_ordered_hits(self):
        by_id = self.provider.search(self.provider.query_from_id("query-hit"))
        by_upload = self.provider.search(self.uploaded_fixture("query-hit"))
        self.assertEqual((by_id.status, by_id.source), ("ready", "fixture"))
        self.assertIsInstance(by_id.results, tuple)
        self.assertEqual([hit.image_id for hit in by_id.results], EXPECTED_IDS)
        self.assertEqual(by_id.to_dict("same-query"), by_upload.to_dict("same-query"))
        expected_fixture = json.loads((ROOT / "demo/fixtures/search_ready.json").read_text(encoding="utf-8"))
        expected_fixture["request_id"] = "same-query"
        self.assertEqual(by_id.to_dict("same-query"), expected_fixture)
        for rank, hit in enumerate(by_id.results, 1):
            self.assertEqual(hit.rank, rank)
            self.assertEqual(hit.thumbnail_url, self.images[hit.image_id]["thumbnail_url"])
            self.assertIsNone(hit.cosine_score)

    def test_k_truncates_server_order_and_never_fills_extra_results(self):
        query = self.provider.query_from_id("query-hit")
        for k in (1, 5, 10, 100):
            with self.subTest(k=k):
                result = self.provider.search(query, k=k)
                self.assertEqual([hit.image_id for hit in result.results], EXPECTED_IDS[:k])
                self.assertLessEqual(len(result.results), k)
                self.assertEqual([hit.rank for hit in result.results], list(range(1, len(result.results) + 1)))

    def test_empty_fixture_id_and_upload_are_ready_without_matches(self):
        for query in (self.provider.query_from_id("query-empty"), self.uploaded_fixture("query-empty")):
            result = self.provider.search(query)
            self.assertEqual((result.status, result.source, result.results), ("ready", "fixture", ()))
            self.assertEqual(result.to_dict("empty-query"), {
                "request_id": "empty-query", "status": "ready", "source": "fixture", "results": [],
            })

    def test_legal_nonfixture_png_jpeg_and_webp_are_algorithm_pending(self):
        for format_name in ("PNG", "JPEG", "WEBP"):
            with self.subTest(format=format_name):
                query = QueryImage.from_bytes(image_bytes(format_name))
                result = self.provider.search(query)
                self.assertEqual((result.status, result.source, result.results), ("algorithm_pending", "none", ()))
                self.assertEqual(result.to_dict("new-image"), {
                    "request_id": "new-image", "status": "algorithm_pending", "source": "none", "results": [],
                })

    def test_invalid_image_bytes_are_explicit_validation_errors(self):
        cases = (b"", b"not an image", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xffbroken")
        for raw in cases:
            with self.subTest(prefix=raw[:12]):
                with self.assertRaises(QueryValidationError) as caught:
                    QueryImage.from_bytes(raw)
                self.assertEqual(caught.exception.code, "invalid_image")

    def test_valid_but_unsupported_format_is_rejected(self):
        with self.assertRaises(QueryValidationError) as caught:
            QueryImage.from_bytes(image_bytes("GIF"))
        self.assertEqual(caught.exception.code, "unsupported_image_format")

    def test_k_requires_a_positive_integer_and_rejects_bool(self):
        query = self.provider.query_from_id("query-hit")
        for k in (0, -1, True, False, 1.5, "10", None, [], {}):
            with self.subTest(k=k):
                with self.assertRaises(QueryValidationError) as caught:
                    self.provider.search(query, k=k)
                self.assertEqual(caught.exception.code, "invalid_k")


if __name__ == "__main__":
    unittest.main()
