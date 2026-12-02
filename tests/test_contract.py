"""Check the JSON response examples against the shipped image resources."""
import hashlib
import json
from pathlib import Path
import unittest
from urllib.parse import urlsplit

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "demo/media"
FIXTURES = ROOT / "demo/fixtures"
EXPECTED_IDS = ["ref-02", "ref-05", "ref-08", "ref-03", "ref-09", "ref-01"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = read_json(MEDIA / "manifest.json")
        cls.images = {item["image_id"]: item for item in cls.manifest["images"]}

    def resource(self, url):
        parsed = urlsplit(url)
        self.assertFalse(parsed.scheme)
        self.assertFalse(parsed.netloc)
        self.assertFalse(parsed.query)
        self.assertFalse(parsed.fragment)
        self.assertTrue(parsed.path.startswith("/media/"), url)
        relative = Path(parsed.path.removeprefix("/media/"))
        self.assertFalse(relative.is_absolute())
        self.assertNotIn("..", relative.parts)
        path = MEDIA / relative
        self.assertTrue(path.is_file(), str(path))
        with Image.open(path) as image:
            image.load()
            self.assertIn(image.format, ("PNG", "JPEG", "WEBP"))
        return path

    def image_record(self, value):
        self.assertEqual(set(value), {"image_id", "title", "thumbnail_url"})
        self.assertTrue(value["title"])
        registered = self.images[value["image_id"]]
        self.assertEqual(value["thumbnail_url"], registered["thumbnail_url"])
        self.resource(value["thumbnail_url"])

    def test_manifest_digests_dimensions_and_distinct_aspect_ratios_are_real(self):
        entries = self.manifest["images"]
        self.assertEqual(len(self.images), len(entries), "image IDs must be unique")
        self.assertEqual(self.manifest["queries"], {"hit": "query-hit", "empty": "query-empty"})
        self.assertEqual(self.manifest["ordered_result_ids"], EXPECTED_IDS)
        self.assertTrue(set(EXPECTED_IDS).issubset(self.images))
        ratios = set()
        for record in entries:
            with self.subTest(image_id=record["image_id"]):
                required = {"image_id", "title", "filename", "thumbnail_url", "width", "height", "sha256", "role"}
                self.assertTrue(required.issubset(record))
                self.assertEqual(record["thumbnail_url"], "/media/" + record["filename"])
                path = self.resource(record["thumbnail_url"])
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])
                with Image.open(path) as image:
                    self.assertEqual(image.size, (record["width"], record["height"]))
                    ratios.add(round(image.width / image.height, 5))
        self.assertGreaterEqual(len(ratios), 2, "the gallery must exercise different image proportions")

    def test_examples_expose_the_two_registered_queries(self):
        response = read_json(FIXTURES / "examples.json")
        self.assertEqual(set(response), {"source", "examples"})
        self.assertEqual(response["source"], "fixture")
        self.assertEqual([item["image_id"] for item in response["examples"]], ["query-hit", "query-empty"])
        for example in response["examples"]:
            self.image_record(example)

    def test_search_responses_preserve_ranking_source_and_unknown_scores(self):
        ready = read_json(FIXTURES / "search_ready.json")
        empty = read_json(FIXTURES / "search_empty.json")
        pending = read_json(FIXTURES / "search_algorithm_pending.json")
        for name, response in (("ready", ready), ("empty", empty), ("pending", pending)):
            with self.subTest(scenario=name):
                self.assertEqual(set(response), {"request_id", "status", "source", "results"})
                self.assertIsInstance(response["request_id"], str)
                self.assertTrue(response["request_id"])
        self.assertEqual((ready["status"], ready["source"]), ("ready", "fixture"))
        self.assertEqual([hit["image_id"] for hit in ready["results"]], EXPECTED_IDS)
        for rank, hit in enumerate(ready["results"], 1):
            self.assertEqual(set(hit), {"rank", "image_id", "thumbnail_url", "cosine_score"})
            self.assertEqual(hit["rank"], rank)
            self.assertIsNone(hit["cosine_score"])
            self.assertEqual(hit["thumbnail_url"], self.images[hit["image_id"]]["thumbnail_url"])
            self.resource(hit["thumbnail_url"])
        self.assertEqual((empty["status"], empty["source"], empty["results"]), ("ready", "fixture", []))
        self.assertEqual((pending["status"], pending["source"], pending["results"]), ("algorithm_pending", "none", []))

    def test_bad_input_examples_use_the_error_envelope(self):
        successes = {"search_ready.json", "search_empty.json", "search_algorithm_pending.json"}
        error_files = [path for path in FIXTURES.glob("search_*.json") if path.name not in successes]
        self.assertIn(FIXTURES / "search_error.json", error_files)
        for path in error_files:
            with self.subTest(fixture=path.name):
                response = read_json(path)
                self.assertEqual(set(response), {"request_id", "error"})
                self.assertIsInstance(response["request_id"], str)
                self.assertTrue(response["request_id"])
                self.assertEqual(set(response["error"]), {"code", "message"})
                for field in ("code", "message"):
                    self.assertIsInstance(response["error"][field], str)
                    self.assertTrue(response["error"][field])

    def test_duplicate_and_experiment_examples_do_not_invent_measurements(self):
        duplicates = read_json(FIXTURES / "duplicates.json")
        self.assertEqual(set(duplicates), {"source", "pairs"})
        self.assertEqual(duplicates["source"], "fixture")
        self.assertTrue(duplicates["pairs"])
        for pair in duplicates["pairs"]:
            self.assertEqual(set(pair), {"pair_id", "label", "left", "right", "variant_type", "hamming_distance", "threshold"})
            self.assertTrue(pair["pair_id"])
            self.assertEqual(pair["label"], "演示图对")
            self.assertEqual(pair["variant_type"], "crop_and_color")
            self.assertIsNone(pair["hamming_distance"])
            self.assertIsNone(pair["threshold"])
            self.image_record(pair["left"])
            self.image_record(pair["right"])
            self.assertNotEqual(pair["left"]["image_id"], pair["right"]["image_id"])
        self.assertEqual(read_json(FIXTURES / "experiments.json"), {"source": "none", "runs": []})


if __name__ == "__main__":
    unittest.main()
