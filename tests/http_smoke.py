#!/usr/bin/env python3
"""Verify a running local Flask service and save real HTTP evidence.

This program neither starts nor stops the server. It uses only the Python
standard library, reads the checked-in media fixtures, and never calls the
duplicates or experiments endpoints.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import uuid
import zlib


MEDIA = Path(__file__).resolve().parents[1] / "demo" / "media"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        # A local test must not upload fixtures through a redirect elsewhere.
        return None


def local_base(value, port=None):
    parsed = urlsplit(value)
    if (parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1")
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("--base-url must be an http URL on localhost or 127.0.0.1 with no path or credentials")
    effective_port = port if port is not None else parsed.port
    if effective_port is not None and not 1 <= effective_port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    host = parsed.hostname + (f":{effective_port}" if effective_port is not None else "")
    return urlunsplit(("http", host, "", "", ""))


def multipart(fields, files):
    boundary = "lsh-http-smoke-" + uuid.uuid4().hex
    body = bytearray()
    for name, value in fields:
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, filename, content_type, data in files:
        body.extend((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
                     f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n').encode())
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), "multipart/form-data; boundary=" + boundary


def nonfixture_png():
    """A valid 1x1 RGB PNG with a fixed pixel, assembled without Pillow."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00\x0d\x39\x5b")) + chunk(b"IEND", b""))


class Smoke:
    def __init__(self, base_url, output):
        self.base_url = base_url
        self.output = output
        self.opener = build_opener(ProxyHandler({}), NoRedirects())
        self.manifest = json.loads((MEDIA / "manifest.json").read_text(encoding="utf-8"))
        self.images = {row["image_id"]: row for row in self.manifest["images"]}
        self.request_ids = set()
        self.fetched_media = set()
        self.evidence = {
            "started_at": datetime.now(timezone.utc).isoformat(), "base_url": base_url,
            "transport": "real_http_urllib", "passed": False, "requests": [],
        }

    def require(self, condition, message):
        if not condition:
            raise AssertionError(message)

    def url(self, target):
        if target.startswith("/") and not target.startswith("//"):
            return self.base_url + target
        parsed, base = urlsplit(target), urlsplit(self.base_url)
        if ((parsed.scheme, parsed.hostname, parsed.port or 80) != (base.scheme, base.hostname, base.port or 80)
                or parsed.username is not None or parsed.password is not None):
            raise ValueError("Refusing a resource URL outside the tested local origin")
        return target

    def request(self, label, method, path, expected_http, *, fields=(), files=(), json_response=False):
        url = self.url(path)
        body, content_type = multipart(fields, files) if method == "POST" else (None, None)
        headers = {"User-Agent": "lsh-http-smoke/1.0"}
        if content_type:
            headers["Content-Type"] = content_type
        record = {
            "label": label, "method": method, "url": url,
            "fields": [{"name": name, "value": value} for name, value in fields],
            "files": [{"name": name, "filename": filename, "content_type": kind,
                       "byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                      for name, filename, kind, data in files],
            "expected_http_status": expected_http,
        }
        self.evidence["requests"].append(record)
        try:
            try:
                response = self.opener.open(Request(url, data=body, headers=headers, method=method), timeout=10)
            except HTTPError as error:
                response = error
            with response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
                status = response.status
                response_type = response.headers.get("Content-Type", "")
                header_request_id = response.headers.get("X-Request-ID")
        except (URLError, OSError) as error:
            record.update({"http_status": None, "network_error": str(error)})
            raise AssertionError(f"{label}: real HTTP request failed: {error}") from error
        record.update({"http_status": status, "content_type": response_type,
                       "response_byte_length": len(raw), "response_sha256": hashlib.sha256(raw).hexdigest(),
                       "json": None, "request_id": None, "response_header_request_id": header_request_id})
        self.require(len(raw) <= MAX_RESPONSE_BYTES, f"{label}: response exceeds evidence size limit")
        if json_response:
            try:
                payload = json.loads(raw)
            except (ValueError, UnicodeError) as error:
                raise AssertionError(f"{label}: expected a JSON response, got {response_type}") from error
            record["json"] = payload
            self.require(isinstance(payload, dict), f"{label}: JSON response must be an object")
            record["request_id"] = payload.get("request_id")
        else:
            payload = None
        self.require(status == expected_http, f"{label}: HTTP {status}, expected {expected_http}; JSON={payload!r}")
        if method == "POST":
            request_id = payload.get("request_id") if isinstance(payload, dict) else None
            self.require(isinstance(request_id, str) and bool(request_id), f"{label}: missing request_id")
            self.require(request_id not in self.request_ids, f"{label}: request_id was reused")
            self.require(not request_id.startswith("example-"), f"{label}: request_id is a static contract example")
            self.request_ids.add(request_id)
            if header_request_id is not None:
                self.require(header_request_id == request_id, f"{label}: response header request ID differs from JSON")
        return payload, raw, record

    def media(self, image_id, url):
        expected = self.images[image_id]
        self.require(url == expected["thumbnail_url"], f"{image_id}: URL differs from manifest")
        if url not in self.fetched_media:
            _, raw, record = self.request(f"media-{image_id}", "GET", url, 200)
            digest = hashlib.sha256(raw).hexdigest()
            record.update({"image_id": image_id, "media_sha256": digest, "expected_media_sha256": expected["sha256"]})
            self.require(digest == expected["sha256"], f"{image_id}: HTTP image bytes differ from manifest")
            self.fetched_media.add(url)

    def search(self, label, fields=(), files=(), *, expected_ids=None, pending=False, error=None):
        payload, _, _ = self.request(label, "POST", "/api/search", 400 if error else 200,
                                     fields=fields, files=files, json_response=True)
        if error:
            self.require(set(payload) == {"request_id", "error"}, f"{label}: incorrect error envelope")
            self.require(isinstance(payload["error"], dict) and payload["error"].get("code") == error,
                         f"{label}: expected error code {error}")
            self.require(isinstance(payload["error"].get("message"), str) and bool(payload["error"]["message"]),
                         f"{label}: error is not readable")
            return payload
        self.require(set(payload) == {"request_id", "status", "source", "results"}, f"{label}: incorrect search envelope")
        self.require((payload["status"], payload["source"]) == (("algorithm_pending", "none") if pending else ("ready", "fixture")),
                     f"{label}: wrong search status/source")
        results = payload["results"]
        self.require(isinstance(results, list), f"{label}: results must be an array")
        self.require([hit.get("image_id") for hit in results] == (expected_ids or []), f"{label}: incorrect result order")
        for rank, hit in enumerate(results, 1):
            self.require(hit.get("rank") == rank and hit.get("cosine_score", "missing") is None,
                         f"{label}: ranks or unknown cosine scores differ from fixture contract")
            self.media(hit["image_id"], hit["thumbnail_url"])
        return payload

    def run(self):
        self.request("root-page", "GET", "/", 200)
        examples, _, _ = self.request("examples", "GET", "/api/examples", 200, json_response=True)
        self.require(examples.get("source") == "fixture" and isinstance(examples.get("examples"), list),
                     "examples: expected fixture source and examples array")
        listed = {item["image_id"]: item for item in examples["examples"]}
        hit_id, empty_id = self.manifest["queries"]["hit"], self.manifest["queries"]["empty"]
        for image_id in (hit_id, empty_id):
            self.require(image_id in listed, f"examples: {image_id} missing")
            self.require(isinstance(listed[image_id].get("title"), str) and bool(listed[image_id]["title"]),
                         f"examples: {image_id} has no readable title")
            self.media(image_id, listed[image_id]["thumbnail_url"])
        ordered = self.manifest["ordered_result_ids"]
        hit_bytes = (MEDIA / self.images[hit_id]["filename"]).read_bytes()
        empty_bytes = (MEDIA / self.images[empty_id]["filename"]).read_bytes()
        upload = [("image", "renamed-query.png", "image/png", hit_bytes)]
        self.search("hit-id-default", [("image_id", hit_id)], expected_ids=ordered)
        self.search("hit-upload-default", files=upload, expected_ids=ordered)
        for k in (1, 5, 10):
            self.search(f"hit-id-k{k}", [("image_id", hit_id), ("k", str(k))], expected_ids=ordered[:k])
            self.search(f"hit-upload-k{k}", [("k", str(k))], upload, expected_ids=ordered[:k])
        self.search("empty-id", [("image_id", empty_id)], expected_ids=[])
        self.search("empty-upload", files=[("image", "empty.png", "image/png", empty_bytes)], expected_ids=[])
        normal_png = nonfixture_png()
        self.require(hashlib.sha256(normal_png).hexdigest() not in {row["sha256"] for row in self.images.values()},
                     "generated ordinary image accidentally matches a fixture")
        self.search("ordinary-valid-upload", files=[("image", "ordinary.png", "image/png", normal_png)], pending=True)
        self.search("damaged-upload", files=[("image", "damaged.png", "image/png", b"not a PNG")], error="invalid_image")
        self.search("both-inputs", [("image_id", hit_id)], upload, error="ambiguous_input")
        self.search("duplicate-image-id", [("image_id", hit_id), ("image_id", empty_id)], error="ambiguous_input")
        self.search("duplicate-image-files", files=upload + upload, error="ambiguous_input")
        self.search("duplicate-k", [("image_id", hit_id), ("k", "1"), ("k", "5")], error="invalid_k")
        for value in ("0", "-1", "1.5", "abc", ""):
            self.search(f"invalid-k-{value!r}", [("image_id", hit_id), ("k", value)], error="invalid_k")
        self.search("unknown-image-id", [("image_id", "unregistered-image-id")], error="unknown_image_id")
        self.search("missing-input", error="missing_input")
        for path in ("/media/manifest.json", "/media/generate.py", "/media/../providers/fixture.py",
                     "/media/%2e%2e/providers/fixture.py"):
            self.request("forbidden-" + path, "GET", path, 404)
        self.evidence["passed"] = True

    def save(self, error=None):
        if error is not None:
            self.evidence["error"] = {"type": type(error).__name__, "message": str(error)}
        self.evidence.update({"finished_at": datetime.now(timezone.utc).isoformat(),
                              "request_count": len(self.evidence["requests"]),
                              "unique_search_request_ids": len(self.request_ids),
                              "verified_media_count": len(self.fetched_media)})
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(self.evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:5000")
    parser.add_argument("--port", type=int, help="override the port on the local base URL")
    parser.add_argument("--output", type=Path, required=True, help="absolute path for local JSON evidence")
    args = parser.parse_args(argv)
    if not args.output.is_absolute():
        parser.error("--output must be an absolute JSON path")
    try:
        base_url = local_base(args.base_url, args.port)
    except ValueError as error:
        parser.error(str(error))
    smoke = Smoke(base_url, args.output)
    try:
        smoke.run()
    except Exception as error:
        smoke.save(error)
        raise
    smoke.save()
    print(f"PASS: {len(smoke.evidence['requests'])} real HTTP requests; evidence: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
