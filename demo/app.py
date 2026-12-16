"""Serve the image retrieval UI, JSON API and sample media."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
import uuid

from flask import Flask, Response, abort, g, jsonify, render_template, request, send_file
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .providers import (
    FixtureSearchProvider, ImageCatalog, MAX_IMAGE_BYTES,
    QueryImage, QueryValidationError, SearchProvider,
)

MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024
PLACEHOLDER = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>图像检索演示</title><main><h1>图像检索演示</h1>
<p>服务已就绪，前端页面正在接入。</p><p><a href="/api/examples">查看本地演示样例</a></p></main></html>"""


def _request_id() -> str:
    if not hasattr(g, "request_id"):
        g.request_id = uuid.uuid4().hex
    return g.request_id


def _error(code: str, message: str, http_status: int):
    return jsonify({"request_id": _request_id(), "error": {"code": code, "message": message}}), http_status


def _parse_query(catalog: ImageCatalog) -> tuple[QueryImage, int, int | None]:
    if request.mimetype != "multipart/form-data":
        raise QueryValidationError("missing_input", "请使用 multipart/form-data 提交图片或本地样例。")
    images = [*request.files.getlist("image"), *request.form.getlist("image")]
    image_ids = [*request.form.getlist("image_id"), *request.files.getlist("image_id")]
    k_values = [*request.form.getlist("k"), *request.files.getlist("k")]
    if len(images) > 1 or len(image_ids) > 1 or (images and image_ids):
        raise QueryValidationError("ambiguous_input", "image 和 image_id 只能提交其中一个，且不能重复。")
    k = 10
    if k_values:
        raw_k = k_values[0]
        if len(k_values) != 1 or not isinstance(raw_k, str) or re.fullmatch(r"[0-9]+", raw_k) is None:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数，且不能重复。")
        try:
            k = int(raw_k)
        except ValueError:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数。") from None
        if k < 1:
            raise QueryValidationError("invalid_k", "返回张数 k 必须是正整数。")
    # C-6: optional multi-probe count. Absent means "use the provider's default",
    # which is what every pre-C-6 request does, so nothing about k or the image
    # input changes for them.
    m = _parse_probe_count()
    if not images and not image_ids:
        raise QueryValidationError("missing_input", "请选择一张图片或本地样例。")
    if images:
        uploaded = images[0]
        if not isinstance(uploaded, FileStorage):
            raise QueryValidationError("invalid_image", "image 必须是上传的图片文件。")
        query = QueryImage.from_bytes(uploaded.read(MAX_IMAGE_BYTES + 1))
    else:
        image_id = image_ids[0]
        if not isinstance(image_id, str):
            raise QueryValidationError("unknown_image_id", "image_id 必须是本地样例 ID。")
        if not image_id:
            raise QueryValidationError("missing_input", "请选择一个本地样例。")
        query = catalog.query_from_id(image_id)
    return query, k, m


def _parse_probe_count() -> int | None:
    """Read the optional ``m`` form field (handbook C-6: 0 / 1 / 2)."""
    values = [*request.form.getlist("m"), *request.files.getlist("m")]
    if not values:
        return None
    raw = values[0]
    if len(values) != 1 or not isinstance(raw, str) or raw not in ("0", "1", "2"):
        raise QueryValidationError("invalid_m", "多探针数 m 只能为 0、1、2，且不能重复。")
    return int(raw)


def _run_search(provider: SearchProvider, query: QueryImage, k: int, m: int | None):
    """Call the provider, forwarding C-6's ``m`` only where it is supported.

    ``probe_limit`` is the provider's declaration that its ``search`` accepts
    ``probes=``. The fixture provider and the reversed test provider do not have
    it, so they are called with ``(query, k)`` exactly as before -- and an
    explicit ``m > 0`` gets a 400 instead of being silently ignored.
    """
    if hasattr(provider, "max_probes"):
        return provider.search(query, k, m=0 if m is None else m)
    limit = getattr(provider, "probe_limit", None)
    if m is None:
        return provider.search(query, k)
    if limit is None:
        if m == 0:
            return provider.search(query, k)
        raise QueryValidationError(
            "invalid_m", f"当前检索提供者不支持多探针 m（收到 m={m}）。")
    if m > int(limit):
        raise QueryValidationError("invalid_m", f"多探针数 m 不能超过 {int(limit)}。")
    return provider.search(query, k, probes=m)


def create_app(provider: SearchProvider | None = None, catalog: ImageCatalog | None = None) -> Flask:
    demo_dir = Path(__file__).resolve().parent
    app = Flask(__name__, static_folder=str(demo_dir / "static"), static_url_path="/static",
                template_folder=str(demo_dir / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    app.json.ensure_ascii = False
    app.logger.setLevel(logging.INFO)
    image_catalog = ImageCatalog() if catalog is None else catalog
    search_provider = FixtureSearchProvider(catalog=image_catalog) if provider is None else provider
    app.extensions["image_catalog"] = image_catalog
    app.extensions["search_provider"] = search_provider

    @app.before_request
    def identify_search_request():
        if request.path == "/api/search" and request.method == "POST":
            _request_id()
            limit = app.config.get("MAX_CONTENT_LENGTH")
            if limit is not None and request.content_length is not None and request.content_length > limit:
                raise RequestEntityTooLarge()

    @app.after_request
    def log_search_response(response):
        if request.path == "/api/search" and request.method == "POST":
            payload = response.get_json(silent=True) or {}
            results = payload.get("results")
            error = payload.get("error") or {}
            record = {"event": "search_response", "request_id": _request_id(),
                      "http_status": response.status_code, "status": payload.get("status"),
                      "source": payload.get("source"),
                      "result_count": len(results) if isinstance(results, list) else None,
                      "error_code": error.get("code")}
            app.logger.info(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        return response

    @app.get("/")
    def index():
        if (demo_dir / "templates" / "index.html").is_file():
            library = getattr(image_catalog, "index", None)
            limit = getattr(search_provider, "max_probes", getattr(search_provider, "probe_limit", None))
            indexed = getattr(image_catalog, "lsh_index", None)
            return render_template("index.html", library=library, max_probes=limit,
                                   angular=getattr(search_provider, "angular", None),
                                   indexed_count=getattr(indexed, "images", 0),
                                   default_probes=app.config.get("DEFAULT_PROBES", 0))
        return Response(PLACEHOLDER, content_type="text/html; charset=utf-8")

    @app.get("/api/examples")
    def examples():
        return jsonify(image_catalog.examples_response())

    @app.get("/api/duplicates")
    def duplicates():
        return jsonify(image_catalog.duplicates_response())

    @app.get("/api/experiments")
    def experiments():
        return jsonify(image_catalog.experiments_response())

    @app.post("/api/search")
    def search():
        query, k, m = _parse_query(image_catalog)
        modes = [*request.form.getlist("mode"), *request.files.getlist("mode")]
        if modes == ["angular"]:
            if m is not None or getattr(search_provider, "angular", None) is None:
                raise QueryValidationError("invalid_mode", "签名筛选需要真实图库，且不能同时指定 m。")
            outcome = search_provider.search(query, k, mode="angular")
        else:
            if modes and modes != ["bands"]:
                raise QueryValidationError("invalid_mode", "检索模式只能为 bands 或 angular，且不能重复。")
            if m is None and hasattr(search_provider, "max_probes"):
                m = app.config.get("DEFAULT_PROBES", 0)
            outcome = _run_search(search_provider, query, k, m)
        return jsonify(outcome.to_dict(_request_id()))

    @app.get("/media/<path:filename>")
    def media(filename):
        resource = image_catalog.media_resource(filename)
        if resource is None:
            abort(404)
        path, content_type = resource
        return send_file(path, mimetype=content_type, conditional=True)

    @app.errorhandler(QueryValidationError)
    def query_error(exc):
        return _error(exc.code, exc.message, 400)

    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(_exc):
        return _error("image_too_large", "图片文件不能超过 10 MiB，或上传请求体过大。", 400)

    @app.errorhandler(HTTPException)
    def http_error(exc):
        code = "not_found" if exc.code == 404 else "http_error"
        return _error(code, "没有找到该资源。" if exc.code == 404 else "请求无法处理，请检查请求后重试。", exc.code or 500)

    @app.errorhandler(Exception)
    def service_error(exc):
        app.logger.exception("service_error request_id=%s exception=%s", _request_id(), type(exc).__name__)
        return _error("internal_error", "服务暂时不可用，请稍后重试。", 500)

    return app


def build_app(provider: str = "fixture", index_dir: Path | None = None, probes: int = 0,
              results_dir: Path | None = None, *, duplicates_dir: Path | None = None,
              measure_recall: bool = False) -> Flask:
    """Build the app for one provider name (handbook C-5: ``fixture|lsh``).

    ``fixture`` is the default and is exactly ``create_app()`` when no index is
    given. ``--index-dir`` serves the exported library thumbnails; ``--provider
    lsh`` additionally swaps the search provider. ``--results-dir`` points the two
    read endpoints at the offline results (C-6: E11 clusters and experiment CSVs).

    ``--results-dir`` requires ``--index-dir`` because every image in a duplicate
    cluster is a library image whose thumbnail only the export can resolve -- a
    cluster page with 404 images would look like a bug in the data.
    """
    if provider not in ("fixture", "lsh"):
        raise SystemExit(f"未知检索提供者 {provider!r}，可选 fixture / lsh")
    if provider == "lsh" and index_dir is None:
        raise SystemExit("--provider lsh 需要 --index-dir（先跑 python -m demo.export_index）")
    if results_dir is not None and index_dir is None:
        raise SystemExit("--results-dir 需要同时给 --index-dir：去重簇要给图库缩略图")
    if probes not in (0, 1, 2):
        raise SystemExit("--probes 只能取 0、1 或 2")
    gallery = index_dir is not None and (Path(index_dir) / "index.sqlite3").is_file()
    if (measure_recall or duplicates_dir is not None) and not (gallery and provider == "lsh"):
        raise SystemExit("--measure-recall 与 --duplicates-dir 需要 demo.export_gallery 导出的真实索引")
    if index_dir is None:
        return create_app()
    if gallery:
        from .providers import gallery as live
        if provider != "lsh":
            raise SystemExit("带图库样例的索引需要 --provider lsh")
        if (Path(index_dir) / "buckets.sqlite").exists():
            raise SystemExit("同一目录检测到两种索引，请分别导出")
        idx = live.LoadedIndex(index_dir)
        engine = live.LSHSearchProvider(idx, measure_recall=measure_recall)
        if probes > engine.max_probes:
            raise SystemExit("--probes 超出当前索引支持范围")
        app = create_app(provider=engine,
                         catalog=live.IndexCatalog(idx, results_dir=results_dir,
                                                   duplicates_dir=duplicates_dir))
        app.config["DEFAULT_PROBES"] = probes
        return app

    from .providers.lsh import (LoadedIndex, LSHSearchProvider, LshImageCatalog,
                                SimHashCandidateRetriever)
    from .results_view import ResultsDirectory

    index = LoadedIndex(index_dir)
    results = None
    if results_dir is not None:
        results = ResultsDirectory(results_dir, tier=index.meta.get("tier"),
                                   thumbnail_url=index.thumbnail_url)
    catalog = LshImageCatalog(index, results=results)
    search_provider = None
    if provider == "lsh":
        search_provider = LSHSearchProvider(
            index, retriever=SimHashCandidateRetriever(index, probes=probes))
    app = create_app(provider=search_provider, catalog=catalog)
    app.config["DEFAULT_PROBES"] = probes
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="本地图像检索演示服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--provider", default="fixture", choices=("fixture", "lsh"),
                        help="fixture=仓库内固定样例（默认），lsh=导出的真实 SimHash 索引")
    parser.add_argument("--index-dir", type=Path, default=None,
                        help="C-5 导出目录（demo.export_index 的输出）")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="离线结果目录（E11 簇与 experiment CSV），去重簇和实验看板读它")
    parser.add_argument("--probes", type=int, default=0, help="默认多探针 m（请求可用 m 覆盖）")
    parser.add_argument("--duplicates-dir", type=Path, help="E7 的 pairs.json 和缩略图所在目录")
    parser.add_argument("--measure-recall", action="store_true", help="逐次核对精确余弦前 100 名")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    build_app(args.provider, args.index_dir, args.probes, args.results_dir,
              duplicates_dir=args.duplicates_dir, measure_recall=args.measure_recall).run(
        host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
