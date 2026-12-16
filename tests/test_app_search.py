"""Test the search HTTP contract with Flask's test client."""
from io import BytesIO
import json
import logging
from pathlib import Path
import sys
import unittest

from PIL import Image
from werkzeug.datastructures import MultiDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.app import create_app
from demo.providers import QueryImage, RankedHit, SearchOutcome


EXPECTED_IDS = ["ref-02", "ref-05", "ref-08", "ref-03", "ref-09", "ref-01"]
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILE_BYTES + 64 * 1024


def encoded_image(format_name="PNG", size=(23, 19), mode="RGB"):
    stream = BytesIO()
    color = 73 if mode == "L" else (19, 71, 133)
    with Image.new(mode, size, color) as image:
        image.save(stream, format=format_name)
    return stream.getvalue()


class AppSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((ROOT / "demo/media/manifest.json").read_text(encoding="utf-8"))
        cls.images = {record["image_id"]: record for record in cls.manifest["images"]}
        cls.hit_bytes = (ROOT / "demo/media" / cls.images["query-hit"]["filename"]).read_bytes()
        cls.empty_bytes = (ROOT / "demo/media" / cls.images["query-empty"]["filename"]).read_bytes()

    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.request_ids = set()
        self.assertTrue(self.app.logger.isEnabledFor(logging.INFO), "the running service must emit response logs")

    def upload(self, raw=None, filename="query.png"):
        return (BytesIO(self.hit_bytes if raw is None else raw), filename)

    def post(self, data, *, app=None, content_type="multipart/form-data"):
        app = app or self.app
        with self.assertLogs(app.logger, level="INFO") as captured:
            response = app.test_client().post("/api/search", data=data, content_type=content_type)
        self.addCleanup(response.request.input_stream.close)
        self.addCleanup(response.close)
        self.assertTrue(response.is_json, response.get_data(as_text=True)[:200])
        body = response.get_json()
        self.assertIsInstance(body, dict)
        request_id = body.get("request_id")
        self.assertIsInstance(request_id, str)
        self.assertTrue(request_id)
        self.assertNotIn(request_id, self.request_ids, "every POST needs a new request ID")
        self.request_ids.add(request_id)
        events = []
        for record in captured.records:
            try:
                event = json.loads(record.getMessage())
            except (ValueError, TypeError):
                continue
            if isinstance(event, dict) and event.get("event") == "search_response":
                events.append(event)
        self.assertEqual(len(events), 1, "each POST must emit one structured response event")
        event = events[0]
        self.assertTrue({"request_id", "http_status", "status", "source", "result_count", "error_code"}.issubset(event))
        self.assertEqual(event["request_id"], request_id)
        self.assertEqual(event["http_status"], response.status_code)
        if response.status_code == 200:
            self.assertEqual(set(body), {"request_id", "status", "source", "results"})
            self.assertEqual(event["status"], body["status"])
            self.assertEqual(event["source"], body["source"])
            self.assertEqual(event["result_count"], len(body["results"]))
            self.assertIsNone(event["error_code"])
        else:
            self.assertEqual(set(body), {"request_id", "error"})
            self.assertEqual(set(body["error"]), {"code", "message"})
            self.assertTrue(body["error"]["code"])
            self.assertTrue(body["error"]["message"])
            self.assertEqual(event["error_code"], body["error"]["code"])
            self.assertIsNone(event["status"])
            self.assertIsNone(event["source"])
            self.assertIsNone(event["result_count"])
        return response, body

    def assert_bad_request(self, data, code):
        response, body = self.post(data)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(body["error"]["code"], code)
        return body

    def test_example_id_and_uploaded_original_return_the_same_six_ranked_images(self):
        by_id_response, by_id = self.post({"image_id": "query-hit"})
        uploaded_response, uploaded = self.post({"image": self.upload()})
        self.assertEqual((by_id_response.status_code, uploaded_response.status_code), (200, 200))
        self.assertEqual((by_id["status"], by_id["source"]), ("ready", "fixture"))
        self.assertEqual(by_id["results"], uploaded["results"])
        self.assertEqual([hit["image_id"] for hit in by_id["results"]], EXPECTED_IDS)
        for rank, hit in enumerate(by_id["results"], 1):
            self.assertEqual(hit["rank"], rank)
            self.assertIsNone(hit["cosine_score"])
            media = self.app.test_client().get(hit["thumbnail_url"])
            self.addCleanup(media.close)
            self.assertEqual(media.status_code, 200)

    def test_k_one_five_and_ten_truncate_the_server_order(self):
        for k in (1, 5, 10):
            with self.subTest(k=k):
                response, body = self.post({"image_id": "query-hit", "k": str(k)})
                self.assertEqual(response.status_code, 200)
                self.assertEqual([hit["image_id"] for hit in body["results"]], EXPECTED_IDS[:k])
                self.assertLessEqual(len(body["results"]), k)

    def test_empty_fixture_and_new_valid_upload_have_distinct_success_states(self):
        for data in ({"image_id": "query-empty"}, {"image": self.upload(self.empty_bytes)}):
            response, body = self.post(data)
            self.assertEqual(response.status_code, 200)
            self.assertEqual((body["status"], body["source"], body["results"]), ("ready", "fixture", []))
        for format_name in ("PNG", "JPEG", "WEBP"):
            with self.subTest(format=format_name):
                response, body = self.post({"image": self.upload(encoded_image(format_name), "new.bin")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual((body["status"], body["source"], body["results"]), ("algorithm_pending", "none", []))

    def test_missing_input_has_a_readable_400_error(self):
        for data in ({}, {"k": "1"}):
            with self.subTest(data=data):
                self.assert_bad_request(data, "missing_input")

    def test_both_inputs_and_duplicate_fields_are_ambiguous_including_cross_storage(self):
        cases = [
            lambda: {"image_id": "query-hit", "image": self.upload()},
            lambda: MultiDict([("image_id", "query-hit"), ("image_id", "query-empty")]),
            lambda: MultiDict([("image", self.upload()), ("image", self.upload(filename="again.png"))]),
            lambda: MultiDict([("image", "form-value"), ("image", self.upload())]),
            lambda: MultiDict([("image_id", "query-hit"), ("image_id", self.upload())]),
        ]
        for number, data in enumerate(cases):
            with self.subTest(case=number):
                self.assert_bad_request(data(), "ambiguous_input")

    def test_k_is_a_positive_ascii_integer_and_cannot_be_empty_or_repeated(self):
        for k in ("", "0", "-1", "1.5", "1e2", "+1", " 1", "1 ", "１", "١", "1\n"):
            with self.subTest(k=k):
                self.assert_bad_request({"image_id": "query-hit", "k": k}, "invalid_k")
        for data in (
            MultiDict([("image_id", "query-hit"), ("k", "1"), ("k", "5")]),
            {"image_id": "query-hit", "k": (BytesIO(b"1"), "k.txt")},
            MultiDict([("image_id", "query-hit"), ("k", "1"), ("k", (BytesIO(b"1"), "k.txt"))]),
        ):
            self.assert_bad_request(data, "invalid_k")

    def test_m_is_one_optional_ascii_digit_and_old_providers_keep_their_schema(self):
        for value in ("", " ", "-1", "3", "00", "1.0", "１", "true", self.upload()):
            with self.subTest(m=str(value)):
                self.assert_bad_request({"image_id": "query-hit", "m": value}, "invalid_m")
        for extra in ("1", self.upload()):
            self.assert_bad_request(MultiDict([("image_id", "query-hit"), ("m", "1"), ("m", extra)]),
                                    "invalid_m")
        for value in ("1", "2"):
            self.assert_bad_request({"image_id": "query-hit", "m": value}, "invalid_m")
        response, body = self.post({"image_id": "query-hit", "m": "0"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["source"], "fixture")
        self.assertNotIn("candidate_count", body)
        self.assertNotIn(b'id="probeSlider"', self.app.test_client().get("/").data)

    def test_unknown_id_empty_damaged_and_unsupported_files_have_distinct_errors(self):
        self.assert_bad_request({"image_id": "no-such-local-image"}, "unknown_image_id")
        for raw in (b"", b"not an image", b"\x89PNG\r\n\x1a\n"):
            with self.subTest(prefix=raw[:12]):
                self.assert_bad_request({"image": self.upload(raw, "pretends-to-be.png")}, "invalid_image")
        self.assert_bad_request({"image": self.upload(encoded_image("GIF"), "pretends-to-be.png")}, "unsupported_image_format")

    def test_file_byte_limit_and_http_body_413_share_the_400_envelope(self):
        # The first multipart body fits under the body cap, isolating the file limit.
        oversized_file = self.hit_bytes + b"\x00" * (MAX_FILE_BYTES + 1 - len(self.hit_bytes))
        self.assertEqual(len(oversized_file), MAX_FILE_BYTES + 1)
        self.assert_bad_request({"image": self.upload(oversized_file)}, "image_too_large")
        # A genuinely oversized HTTP body exercises Flask's 413 error mapping.
        response, body = self.post(b"x" * (MAX_BODY_BYTES + 1), content_type="multipart/form-data; boundary=upload-test")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(body["error"]["code"], "image_too_large")

    def test_real_compressed_png_above_twenty_million_pixels_is_rejected(self):
        raw = encoded_image(size=(5001, 4000), mode="L")
        self.assertLess(len(raw), 1024 * 1024)
        with Image.open(BytesIO(raw)) as image:
            self.assertGreater(image.width * image.height, 20_000_000)
        self.assert_bad_request({"image": self.upload(raw)}, "image_too_many_pixels")

    def test_examples_and_media_only_publish_registered_decodable_images(self):
        client = self.app.test_client()
        examples = client.get("/api/examples")
        self.assertEqual(examples.status_code, 200)
        self.assertEqual(examples.get_json(), json.loads((ROOT / "demo/fixtures/examples.json").read_text()))
        for record in self.images.values():
            with self.subTest(image_id=record["image_id"]):
                response = client.get(record["thumbnail_url"])
                self.addCleanup(response.close)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.content_type.startswith("image/"))
                self.assertEqual(response.data, (ROOT / "demo/media" / record["filename"]).read_bytes())
                with Image.open(BytesIO(response.data)) as image:
                    image.load()
                    self.assertEqual(image.size, (record["width"], record["height"]))
        private_paths = (
            "/media/manifest.json", "/media/generate.py", "/media/README.md", "/media/not-registered.png",
            "/media/", "/media/../providers/interfaces.py", "/media/%2e%2e%2fproviders%2finterfaces.py",
            "/media/ref-02.png/../../manifest.json",
        )
        for path in private_paths:
            with self.subTest(path=path):
                self.assertEqual(client.get(path).status_code, 404)

    def test_search_only_replacement_changes_order_and_source_without_catalog_methods(self):
        class SearchOnlyProvider:
            def __init__(self):
                self.calls = []

            def search(self, query, k=10):
                self.calls.append((query, k))
                hits = tuple(RankedHit(rank, image_id, AppSearchTests.images[image_id]["thumbnail_url"])
                             for rank, image_id in enumerate(("ref-09", "ref-02"), 1))
                return SearchOutcome(status="ready", source="lsh", results=hits[:k])

        provider = SearchOnlyProvider()
        app = create_app(provider=provider)
        app.config["TESTING"] = True
        response, body = self.post({"image_id": "query-hit", "k": "2"}, app=app)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["source"], "lsh")
        self.assertEqual([hit["image_id"] for hit in body["results"]], ["ref-09", "ref-02"])
        self.assertEqual(len(provider.calls), 1)
        self.assertIsInstance(provider.calls[0][0], QueryImage)
        self.assertEqual(provider.calls[0][1], 2)
        self.assertEqual(app.test_client().get("/api/examples").status_code, 200)

    def test_provider_failure_returns_500_json_instead_of_zero_matches(self):
        class BrokenProvider:
            def search(self, query, k=10):
                raise RuntimeError("private-provider-failure-details")

        app = create_app(provider=BrokenProvider())
        app.config["TESTING"] = True
        response, body = self.post({"image_id": "query-hit"}, app=app)
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("private-provider-failure-details", json.dumps(body))
        self.assertNotIn("results", body)

    def test_root_provides_a_local_page_when_frontend_template_is_absent(self):
        response = self.app.test_client().get("/")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content_type.startswith("text/html"))
        self.assertRegex(response.get_data(as_text=True), r"(?i)LSH|图像|检索")


if __name__ == "__main__":
    unittest.main()
