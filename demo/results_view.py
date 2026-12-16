"""C-6 read views: what the offline pipeline actually produced.

Handbook 906-913 asks the demo's two read endpoints to stop answering from a
frozen manifest: ``/api/duplicates`` must read the E7/E11 near-duplicate result
and fill in the real ``hamming_distance``/``threshold``, and ``/api/experiments``
must read the experiment CSVs so the page can draw theory-vs-measured, scale and
parallelism curves.

Design notes:

* **an empty results directory is not an error.** Both endpoints keep their
  contract shape (``{"source": "none", ...}``) when there is nothing to read, so a
  fresh clone still serves the fixture demonstration and the frozen
  ``demo/fixtures/*.json`` checks keep passing.
* **a mixin, not a replacement catalog.** ``ImageCatalog`` owns the sample media,
  thumbnails and checksums; :class:`ResultViewsMixin` only overrides the two
  result responses, so :class:`LshImageCatalog` (exported thumbnails) and
  :class:`ResultCatalog` (repo media) share one implementation and
  ``demo/app.py``'s routes stay untouched.
* **payloads are capped and ordered deterministically.** Clusters are "largest
  first, then lowest label", pairs inside a cluster are "highest score first,
  then ascending ids", CSV rows are capped with an explicit ``truncated`` flag.
  A response that reshuffled between two requests would make the page flicker and
  the tests flaky.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re

from .providers.fixture import ImageCatalog

__all__ = [
    "CLUSTER_ALGO_PREFERENCE",
    "MAX_CLUSTERS",
    "MAX_MEMBERS_PER_CLUSTER",
    "MAX_PAIRS_PER_CLUSTER",
    "MAX_ROWS_PER_RUN",
    "ResultCatalog",
    "ResultViewsMixin",
    "ResultsDirectory",
    "RUN_NAMES",
]

#: How many clusters the duplicates view shows (largest first).
MAX_CLUSTERS = 12
#: Members listed per cluster, and pairs listed per cluster.
MAX_MEMBERS_PER_CLUSTER = 12
MAX_PAIRS_PER_CLUSTER = 4
#: Rows sent per experiment CSV; ``truncated`` says when this bit.
MAX_ROWS_PER_RUN = 400

#: ``mih`` first: the API field is ``hamming_distance``, and pHash-MIH is the only
#: family whose edges carry a real Hamming distance (B-5 stores ``distance`` null
#: for the cosine verifiers).
CLUSTER_ALGO_PREFERENCE = ("mih", "simhash", "minhash")

#: ``clusters_<algo>_<tier>.parquet`` + a sibling ``_report.json`` from E11.
CLUSTER_PATTERN = re.compile(r"^clusters_(?P<algo>[a-z]+)_(?P<tier>[sml])\.parquet$")
TIER_SUFFIX = re.compile(r"_(?P<tier>[sml])$")

#: Human names for the dashboards; an unknown stem falls back to the file name.
RUN_NAMES = {
    "e01": "E1 特征选型与白化",
    "e02": "E2 理论 vs 实测",
    "e03": "E3 端到端 mAP 损失",
    "e04": "E4 规模曲线",
    "e05": "E5 并行度",
    "e08": "E8 倾斜治理",
    "e11": "E11 连通分量",
    "params": "A-3 参数网格（理论）",
}

#: Which CSVs the dashboard reads. ``metrics_*.csv`` is contract 16.5's unified
#: table, ``e??_*.csv`` the per-experiment tables, ``params_*.csv`` the theory grid.
CSV_GLOBS = ("metrics_*.csv", "e[0-9][0-9]_*.csv", "params_*.csv")

VARIANT_TYPES = {
    "mih": "pHash 汉明近重复",
    "simhash": "SimHash 余弦近重复",
    "minhash": "MinHash 近重复",
}


class ResultsDirectory:
    """Read-only view over ``{results_root}`` for the two C-6 endpoints.

    ``tier`` picks which cluster artifact to prefer; ``thumbnail_url`` maps a
    library image id to its URL (the exported index owns that mapping, see
    :class:`demo.providers.lsh.LoadedIndex`).  Without a thumbnail function the
    convention ``/media/lsh/<id>.jpg`` is used, which is what the export serves.
    """

    def __init__(self, root, *, tier: str | None = None, thumbnail_url=None):
        self.root = Path(root)
        self.tier = None if tier is None else str(tier).upper()
        self._thumbnail_url = thumbnail_url

    # ---- shared helpers --------------------------------------------------

    def _image(self, image_id: int) -> dict:
        value = int(image_id)
        url = (self._thumbnail_url(value) if callable(self._thumbnail_url)
               else f"/media/lsh/{value}.jpg")
        # The library has no titles; the id is the honest label, and the page
        # requires a non-empty ``title`` for every comparison image.
        return {"image_id": str(value), "title": str(value), "thumbnail_url": url}

    # ---- /api/experiments ------------------------------------------------

    def _csv_files(self) -> list[Path]:
        found: dict[str, Path] = {}
        for pattern in CSV_GLOBS:
            for path in self.root.glob(pattern):
                if path.is_file():
                    found[path.name] = path
        return [found[name] for name in sorted(found)]

    def _run_entry(self, path: Path) -> dict | None:
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = list(reader.fieldnames or [])
                rows: list[dict] = []
                truncated = False
                for row in reader:
                    if len(rows) >= MAX_ROWS_PER_RUN:
                        truncated = True
                        break
                    rows.append({key: ("" if value is None else value)
                                 for key, value in row.items() if key is not None})
        except OSError:
            return None
        if not fields:
            return None

        stem = path.stem
        run_id = stem[len("metrics_"):] if stem.startswith("metrics_") else stem
        tier = None
        matched = TIER_SUFFIX.search(run_id)
        if matched:
            run_id, tier = run_id[:matched.start()], matched.group("tier").upper()
        if tier is None:
            tier = next((row.get("tier") for row in rows if row.get("tier")), None)
        prefix = run_id[:3] if re.fullmatch(r"e[0-9]{2}.*", run_id) else run_id.split("_")[0]
        return {
            "run_id": run_id,
            "name": RUN_NAMES.get(prefix, path.stem),
            "tier": tier or "—",
            "status": "ok" if rows else "empty",
            "file": path.name,
            "rows": len(rows),
            "truncated": truncated,
            "fields": fields,
            "data": rows,
        }

    def experiments_response(self) -> dict:
        """``GET /api/experiments`` reading the committed experiment CSVs."""
        if not self.root.is_dir():
            return {"source": "none", "runs": []}
        runs = [run for run in (self._run_entry(path) for path in self._csv_files()) if run]
        # Ordered by run id, not by file name: ``metrics_e03.csv`` has to come
        # before ``e04_scale_s.csv`` on the dashboard whatever the prefixes are.
        runs.sort(key=lambda run: run["run_id"])
        if not runs:
            return {"source": "none", "runs": []}
        return {"source": "results", "results_dir": str(self.root), "runs": runs}

    # ---- /api/duplicates -------------------------------------------------

    def _cluster_artifacts(self) -> list[tuple[str, str, Path, Path, Path]]:
        """Every usable ``(algo, tier, clusters, report, edges)`` set on disk."""
        found = []
        if not self.root.is_dir():
            return found
        for path in sorted(self.root.glob("clusters_*.parquet")):
            matched = CLUSTER_PATTERN.match(path.name)
            if not matched:
                continue
            algo, tier = matched.group("algo"), matched.group("tier")
            report = path.with_name(f"clusters_{algo}_{tier}_report.json")
            edges = self.root / f"edges_{algo}_{tier}.parquet"
            if report.is_file() and edges.exists():
                found.append((algo, tier, path, report, edges))
        return found

    def _choose_artifact(self):
        available = self._cluster_artifacts()
        if not available:
            return None

        def rank(item):
            algo, tier, *_ = item
            algo_rank = (CLUSTER_ALGO_PREFERENCE.index(algo)
                         if algo in CLUSTER_ALGO_PREFERENCE else len(CLUSTER_ALGO_PREFERENCE))
            tier_rank = 0 if (self.tier is not None and tier.upper() == self.tier) else 1
            return (tier_rank, algo_rank, algo, tier)

        return sorted(available, key=rank)[0]

    @staticmethod
    def _read_clusters(path: Path) -> dict[int, list[int]]:
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["id", "label"])
        grouped: dict[int, list[int]] = {}
        for image_id, label in zip(table.column("id").to_pylist(),
                                   table.column("label").to_pylist()):
            grouped.setdefault(int(label), []).append(int(image_id))
        return grouped

    @staticmethod
    def _read_edges(path: Path) -> list[tuple[int, int, float, int | None]]:
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["id_a", "id_b", "score", "distance"])
        return [
            (int(a), int(b), float(score), None if distance is None else int(distance))
            for a, b, score, distance in zip(
                table.column("id_a").to_pylist(), table.column("id_b").to_pylist(),
                table.column("score").to_pylist(), table.column("distance").to_pylist(),
            )
        ]

    def duplicates_response(self) -> dict:
        """``GET /api/duplicates`` reading the E11 cluster artifact.

        Returns ``{"source": "none", "clusters": [], "pairs": []}`` when no
        cluster artifact exists yet: that is "E11 还没跑", which the page shows as
        an empty view rather than an error.
        """
        chosen = self._choose_artifact()
        if chosen is None:
            return {"source": "none", "clusters": [], "pairs": []}
        algo, tier, clusters_path, report_path, edges_path = chosen
        report = json.loads(report_path.read_text(encoding="utf-8"))
        threshold = report.get("threshold")
        try:
            grouped = self._read_clusters(clusters_path)
            edges = self._read_edges(edges_path)
        except Exception:                                    # pragma: no cover - corrupt artifact
            return {"source": "none", "clusters": [], "pairs": []}

        multi = {label: sorted(members) for label, members in grouped.items()
                 if len(members) >= 2}
        ordered = sorted(multi.items(), key=lambda item: (-len(item[1]), item[0]))[:MAX_CLUSTERS]
        displayed = {label for label, _ in ordered}

        inside: dict[int, list[tuple[int, int, float, int | None]]] = {
            label: [] for label in displayed
        }
        owner = {image_id: label for label, members in multi.items() for image_id in members}
        for id_a, id_b, score, distance in edges:
            label = owner.get(id_a)
            if label in displayed and owner.get(id_b) == label:
                inside[label].append((id_a, id_b, score, distance))

        variant = VARIANT_TYPES.get(algo, f"{algo} 近重复")
        hamming_threshold = (round(64 * (1.0 - float(threshold)))
                             if threshold is not None and algo == "mih" else None)
        clusters, pairs = [], []
        for rank, (label, members) in enumerate(ordered, 1):
            cluster_id = f"cluster-{label}"
            caption = f"簇 #{rank} · {len(members)} 张"
            clusters.append({
                "cluster_id": cluster_id,
                "label": caption,
                "size": len(members),
                "threshold": threshold,
                "members": [self._image(image_id)
                            for image_id in members[:MAX_MEMBERS_PER_CLUSTER]],
            })
            ranked = sorted(inside[label], key=lambda edge: (-edge[2], edge[0], edge[1]))
            for position, (id_a, id_b, score, distance) in enumerate(
                    ranked[:MAX_PAIRS_PER_CLUSTER], 1):
                left, right = sorted((id_a, id_b))
                pairs.append({
                    "pair_id": f"{cluster_id}-{position}",
                    "cluster_id": cluster_id,
                    "label": caption,
                    "left": self._image(left),
                    "right": self._image(right),
                    "variant_type": variant,
                    "hamming_distance": distance,
                    "threshold": threshold,
                    "score": round(score, 6),
                })

        return {
            "source": "e11",
            "algo": algo,
            "tier": tier.upper(),
            "threshold": threshold,
            "hamming_threshold": hamming_threshold,
            "clusters_total": len(multi),
            "clusters_returned": len(clusters),
            "pairs_total": len(edges),
            "clusters": clusters,
            "pairs": pairs,
        }


class ResultViewsMixin:
    """Overrides the two read responses when a :class:`ResultsDirectory` is set.

    Without one, ``super()`` answers from the fixture catalog exactly as before.
    """

    results: ResultsDirectory | None = None

    def duplicates_response(self) -> dict:
        if self.results is None:
            return super().duplicates_response()
        return self.results.duplicates_response()

    def experiments_response(self) -> dict:
        if self.results is None:
            return super().experiments_response()
        return self.results.experiments_response()


class ResultCatalog(ResultViewsMixin, ImageCatalog):
    """Repo sample media plus real results views (the index lives elsewhere)."""

    def __init__(self, results: ResultsDirectory, media_dir=None):
        super().__init__(media_dir)
        self.results = results
