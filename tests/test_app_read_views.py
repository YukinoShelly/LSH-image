"""Exercise the duplicate and experiment endpoints through HTTP and real catalog image files."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.app import create_app
from demo.providers import ImageCatalog


MEDIA = ROOT / "demo/media"
FIXTURES = ROOT / "demo/fixtures"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class AppReadViewsTests(unittest.TestCase):
    def get_json(self, client, path):
        with client.get(path) as response:
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            self.assertTrue(response.is_json)
            return response.get_json()

    def assert_pair_resources(self, client, body, manifest):
        images = {record["image_id"]: record for record in manifest["images"]}
        for pair in body["pairs"]:
            self.assertEqual(pair["label"], "演示图对")
            self.assertIsNone(pair["hamming_distance"])
            self.assertIsNone(pair["threshold"])
            for side in ("left", "right"):
                with self.subTest(pair=pair["pair_id"], side=side):
                    image = pair[side]
                    registered = images[image["image_id"]]
                    self.assertEqual(image["thumbnail_url"], registered["thumbnail_url"])
                    with client.get(image["thumbnail_url"]) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertTrue(response.content_type.startswith("image/"))
                        raw = response.get_data()
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), registered["sha256"])
                    with Image.open(BytesIO(raw)) as decoded:
                        decoded.load()
                        self.assertEqual(decoded.size, (registered["width"], registered["height"]))

    def test_default_get_responses_match_both_frozen_json_examples(self):
        app = create_app()
        app.config["TESTING"] = True
        client = app.test_client()
        for endpoint, fixture in (
            ("/api/duplicates", "duplicates.json"),
            ("/api/experiments", "experiments.json"),
        ):
            with self.subTest(endpoint=endpoint):
                self.assertEqual(self.get_json(client, endpoint), load_json(FIXTURES / fixture))
        self.assertEqual(self.get_json(client, "/api/experiments"), {"source": "none", "runs": []})

    def test_duplicate_left_and_right_urls_serve_the_registered_real_images(self):
        app = create_app()
        app.config["TESTING"] = True
        client = app.test_client()
        body = self.get_json(client, "/api/duplicates")
        self.assertEqual(body["source"], "fixture")
        self.assertTrue(body["pairs"])
        self.assert_pair_resources(client, body, load_json(MEDIA / "manifest.json"))

    def test_reinitializing_catalog_with_replaced_pair_changes_the_http_response(self):
        original_manifest_bytes = (MEDIA / "manifest.json").read_bytes()
        with tempfile.TemporaryDirectory(prefix="lsh-read-views-") as temporary:
            media_dir = Path(temporary)
            manifest = json.loads(original_manifest_bytes)
            for record in manifest["images"]:
                shutil.copy2(MEDIA / record["filename"], media_dir / record["filename"])
            manifest_path = media_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            before_app = create_app(catalog=ImageCatalog(media_dir=media_dir))
            before_app.config["TESTING"] = True
            before = self.get_json(before_app.test_client(), "/api/duplicates")
            self.assertEqual(before, load_json(FIXTURES / "duplicates.json"))

            # Reverse the existing real crop/colour pair only in the temporary
            # catalog; the shipped pair and every image's checksum stay intact.
            pair = manifest["duplicate_pair"]
            pair["left_id"], pair["right_id"] = pair["right_id"], pair["left_id"]
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            after_app = create_app(catalog=ImageCatalog(media_dir=media_dir))
            after_app.config["TESTING"] = True
            client = after_app.test_client()
            after = self.get_json(client, "/api/duplicates")
            self.assertNotEqual(after, before)
            self.assertEqual(after["pairs"][0]["left"], before["pairs"][0]["right"])
            self.assertEqual(after["pairs"][0]["right"], before["pairs"][0]["left"])
            self.assertEqual(after["source"], "fixture")
            self.assert_pair_resources(client, after, manifest)
            self.assertEqual(self.get_json(client, "/api/experiments"), {"source": "none", "runs": []})
        self.assertEqual((MEDIA / "manifest.json").read_bytes(), original_manifest_bytes)

    def test_read_views_are_independent_of_a_provider_with_only_search(self):
        class SearchOnlyProvider:
            def __init__(self):
                self.calls = 0

            def search(self, query, k=10):
                self.calls += 1
                raise AssertionError("read views must not execute a search")

        provider = SearchOnlyProvider()
        app = create_app(provider=provider)
        app.config["TESTING"] = True
        client = app.test_client()
        self.assertEqual(self.get_json(client, "/api/duplicates"), load_json(FIXTURES / "duplicates.json"))
        self.assertEqual(self.get_json(client, "/api/experiments"), load_json(FIXTURES / "experiments.json"))
        self.assertEqual(provider.calls, 0)


if __name__ == "__main__":
    unittest.main()
