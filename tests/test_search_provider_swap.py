"""Compare the normal and standalone replacement app through identical HTTP calls."""
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from demo.app import create_app
from serve_test_provider import create_test_app


class SearchProviderSwapTests(unittest.TestCase):
    def setUp(self):
        self.default = create_app()
        self.replacement = create_test_app()
        for app in (self.default, self.replacement):
            app.config["TESTING"] = True

    def post(self, app, data):
        with self.assertLogs(app.logger, level="INFO"):
            response = app.test_client().post("/api/search", data=data, content_type="multipart/form-data")
        self.addCleanup(response.request.input_stream.close)
        self.addCleanup(response.close)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.is_json)
        body = response.get_json()
        self.assertEqual(set(body), {"request_id", "status", "source", "results"})
        self.assertTrue(body["request_id"])
        return body

    def test_same_k_five_request_changes_only_hit_order_and_ranks(self):
        request = {"image_id": "query-hit", "k": "5"}
        default = self.post(self.default, request)
        replacement = self.post(self.replacement, request)
        self.assertEqual([hit["image_id"] for hit in default["results"]],
                         ["ref-02", "ref-05", "ref-08", "ref-03", "ref-09"])
        self.assertEqual([hit["image_id"] for hit in replacement["results"]],
                         ["ref-09", "ref-03", "ref-08", "ref-05", "ref-02"])
        self.assertEqual([hit["rank"] for hit in replacement["results"]], [1, 2, 3, 4, 5])
        self.assertEqual((default["status"], default["source"]), ("ready", "fixture"))
        self.assertEqual((replacement["status"], replacement["source"]), ("ready", "fixture"))
        originals = {hit["image_id"]: hit for hit in default["results"]}
        for hit in replacement["results"]:
            original = originals[hit["image_id"]]
            self.assertEqual(set(hit), set(original))
            self.assertEqual(hit["thumbnail_url"], original["thumbnail_url"])
            self.assertIsNone(hit["cosine_score"])
        manifest = json.loads((ROOT / "demo/media/manifest.json").read_text(encoding="utf-8"))
        query = next(record for record in manifest["images"] if record["image_id"] == "query-hit")
        raw = (ROOT / "demo/media" / query["filename"]).read_bytes()
        uploaded = self.post(self.replacement, {"image": (BytesIO(raw), query["filename"]), "k": "5"})
        self.assertEqual(uploaded["results"], replacement["results"])
        self.assertEqual((uploaded["status"], uploaded["source"]), ("ready", "fixture"))

    def test_empty_and_algorithm_pending_responses_keep_the_original_meaning(self):
        buffer = BytesIO()
        with Image.new("RGB", (19, 13), (41, 89, 151)) as image:
            image.save(buffer, format="PNG")
        raw = buffer.getvalue()
        cases = (
            ("empty fixture", lambda: {"image_id": "query-empty"}, ("ready", "fixture")),
            ("new image", lambda: {"image": (BytesIO(raw), "new.png")}, ("algorithm_pending", "none")),
        )
        for name, data, expected in cases:
            with self.subTest(scenario=name):
                default = self.post(self.default, data())
                replacement = self.post(self.replacement, data())
                for body in (default, replacement):
                    self.assertEqual((body["status"], body["source"]), expected)
                    self.assertEqual(body["results"], [])
                default.pop("request_id")
                replacement.pop("request_id")
                self.assertEqual(replacement, default)


if __name__ == "__main__":
    unittest.main()
