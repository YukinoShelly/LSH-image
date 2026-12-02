"""Serve a fixture-only adapter that reverses the selected Top-k results.

Run with the project's virtualenv Python:
    python tests/serve_test_provider.py --host 127.0.0.1 --port 5001

The response keeps the original fixture/none source and unknown cosine scores.
This adapter demonstrates replacement through create_app; it implements no LSH.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.app import create_app
from demo.providers import FixtureSearchProvider, ImageCatalog, QueryImage, SearchOutcome


class ReversedFixtureSearchProvider:
    """Reverse the delegate's selected hits while retaining its other semantics."""

    def __init__(self, catalog: ImageCatalog):
        self._delegate = FixtureSearchProvider(catalog=catalog)

    def search(self, query: QueryImage, k: int = 10) -> SearchOutcome:
        outcome = self._delegate.search(query, k)
        hits = tuple(replace(hit, rank=rank)
                     for rank, hit in enumerate(reversed(outcome.results), 1))
        return replace(outcome, results=hits)


def create_test_app():
    catalog = ImageCatalog()
    return create_app(provider=ReversedFixtureSearchProvider(catalog), catalog=catalog)


def main(argv=None):
    parser = argparse.ArgumentParser(description="反转样例 Top-k 的可替换适配器验证服务（无真实 LSH）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    create_test_app().run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
