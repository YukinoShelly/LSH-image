"""C-6 acceptance: the demo reads real results, and the m slider is honest.

Handbook 906-913 asks for three things, all of them backward compatible:

* ``POST /api/search`` accepts an optional ``m`` (0 / 1 / 2) and the response may
  carry ``candidate_count``;
* ``GET /api/duplicates`` reads the E7/E11 result and fills in the real
  ``hamming_distance`` and ``threshold``;
* ``GET /api/experiments`` reads ``results/metrics_*.csv`` and the experiment
  CSVs, so the page can draw theory-vs-measured, scale and parallelism curves.

The regression half matters as much as the new half: every check here also pins
that the fixture provider's response body still has exactly its four keys and
that ``demo/fixtures/*.json`` still describe a fresh checkout.
"""

import csv
import json
import re
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo.app import build_app, create_app
from demo.providers import FixtureSearchProvider
from demo.providers.lsh import LSHSearchProvider, build_lsh_provider
from demo.results_view import (
    MAX_CLUSTERS,
    MAX_ROWS_PER_RUN,
    ResultCatalog,
    ResultsDirectory,
)
from tests.test_lsh_provider import (
    IMAGES,
    OFFSET,
    ConstantExtractor,
    ExportedFixture,
    png_bytes,
)

FIXTURES = ROOT / "demo" / "fixtures"


class HttpFixture(ExportedFixture):
    """Builds apps whose catalog carries a results directory (C-6)."""

    def build_app(self, *, with_results=True, extractor=None, probes=0):
        self.results_dir = self.root / "results"
        if with_results:
            write_cluster_artifacts(self.results_dir, self.ids)
            write_experiment_csvs(self.results_dir)
        provider, catalog = build_lsh_provider(
            self.out_dir, probes=probes,
            extractor=extractor or ConstantExtractor(self.matrix[0]),
        )
        self.addCleanup(catalog.lsh_index.close)
        if with_results:
            catalog.results = ResultsDirectory(
                self.results_dir, tier="S",
                thumbnail_url=catalog.lsh_index.thumbnail_url)
        app = create_app(provider=provider, catalog=catalog)
        app.config["TESTING"] = True
        return app

    def post(self, app=None, **fields):
        """POST /api/search with an uploaded PNG unless ``image_id`` is given."""
        app = app or self.app
        data = {}
        if "image_id" in fields:
            data["image_id"] = fields["image_id"]
        else:
            data["image"] = (BytesIO(png_bytes(colour=(17, 120, 200))), "query.png")
        for name in ("k", "m"):
            if name in fields:
                data[name] = fields[name]
        with self.assertLogs(app.logger, level="INFO"):
            response = app.test_client().post(
                "/api/search", data=data, content_type="multipart/form-data")
        self.addCleanup(response.close)
        return response


def write_cluster_artifacts(root: Path, ids, *, algo="mih", tier="s", threshold=0.875):
    """E11's three demo artifacts: clusters, edges and the report json."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    # cluster A: 4 members, cluster B: 3 members, plus a singleton that must not
    # be shown as a duplicate.
    a, b = ids[0:4], ids[4:7]
    rows = [(image_id, a[0]) for image_id in a] + [(image_id, b[0]) for image_id in b]
    rows.append((ids[7], ids[7]))
    pq.write_table(pa.table({
        "id": pa.array([row[0] for row in rows], pa.int64()),
        "label": pa.array([row[1] for row in rows], pa.int64()),
    }), root / f"clusters_{algo}_{tier}.parquet")

    distances = [1, 2, 3, 4, 5, 6]
    edges = []
    for position in range(len(a) - 1):
        edges.append((a[position], a[position + 1]))
    edges.append((a[0], a[3]))
    edges.append((b[0], b[1]))
    edges.append((b[1], b[2]))
    pq.write_table(pa.table({
        "id_a": pa.array([edge[0] for edge in edges], pa.int64()),
        "id_b": pa.array([edge[1] for edge in edges], pa.int64()),
        "score": pa.array([1.0 - d / 64.0 for d in distances], pa.float64()),
        "distance": pa.array(distances, pa.int64()),
    }), root / f"edges_{algo}_{tier}.parquet")

    (root / f"clusters_{algo}_{tier}_report.json").write_text(
        json.dumps({"algo": algo, "tier": tier.upper(), "threshold": threshold,
                    "clusters": 3, "multi_clusters": 2}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def write_experiment_csvs(root: Path, *, rows=3):
    root.mkdir(parents=True, exist_ok=True)
    unified = ["exp", "tier", "algo", "feature", "b", "r", "m", "k_sig", "seed",
               "n_parts", "workers", "brute_map", "lsh_map", "map_loss", "recall_at_100",
               "cand_rate", "pred_recall", "pred_cand_rate", "stage_time_s",
               "shuffle_read_bytes", "shuffle_write_bytes", "notes"]
    with (root / "metrics_e03.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=unified, lineterminator="\n")
        writer.writeheader()
        for index in range(rows):
            writer.writerow({**{name: "" for name in unified},
                             "exp": "e03", "tier": "S", "algo": "simhash",
                             "b": str(128 - index), "r": "10", "m": str(index),
                             "brute_map": "0.8720", "lsh_map": f"0.86{index}8"})
    with (root / "e04_scale_s.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["exp", "label", "records", "median_s", "shuffle_read_bytes"],
            lineterminator="\n")
        writer.writeheader()
        writer.writerow({"exp": "e04", "label": "S-real", "records": "32098",
                         "median_s": "3.49", "shuffle_read_bytes": "24672010"})
    (root / "notes.csv").write_text("not,an,experiment\n1,2,3\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# C-6-1: the m slider and candidate_count
# ---------------------------------------------------------------------------


class ProbeCountTest(HttpFixture):
    def setUp(self):
        self.app = self.build_app(with_results=False)

    def test_response_carries_candidate_count_for_a_real_retriever(self):
        body = self.post(k="5").get_json()
        self.assertEqual((body["status"], body["source"]), ("ready", "lsh"))
        self.assertIsInstance(body["candidate_count"], int)
        self.assertGreaterEqual(body["candidate_count"], len(body["results"]))
        self.assertEqual(set(body), {"request_id", "status", "source", "results",
                                     "candidate_count"})

    def test_m_zero_is_accepted_and_matches_the_default(self):
        default = self.post(k="5").get_json()
        explicit = self.post(k="5", m="0").get_json()
        self.assertEqual(explicit["candidate_count"], default["candidate_count"])
        self.assertEqual([hit["image_id"] for hit in explicit["results"]],
                         [hit["image_id"] for hit in default["results"]])

    def test_candidate_count_grows_with_m(self):
        counts = [self.post(k="5", m=str(m)).get_json()["candidate_count"] for m in (0, 1, 2)]
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[1], counts[0], "m=1 必须比 m=0 多查桶")
        self.assertGreaterEqual(counts[2], counts[1])

    def test_m_does_not_change_the_ranking_of_recall_critical_hits(self):
        """Multi-probe only adds candidates; the top hit stays the same image."""
        plain = self.post(k="5", m="0").get_json()
        probed = self.post(k="5", m="2").get_json()
        self.assertEqual(plain["results"][0]["image_id"], probed["results"][0]["image_id"])

    def test_invalid_m_is_a_400_with_its_own_code(self):
        for bad in ("x", "-1", "1.5", "", " 1"):
            with self.subTest(m=bad):
                response = self.post(k="5", m=bad)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json()["error"]["code"], "invalid_m")

    def test_repeated_m_is_rejected(self):
        response = self.app.test_client().post(
            "/api/search",
            data={"image_id": "ref-02", "k": "5", "m": ["0", "1"]},
            content_type="multipart/form-data")
        self.addCleanup(response.close)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "invalid_m")

    def test_m_above_the_slider_range_is_rejected(self):
        response = self.post(k="5", m="3")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"]["code"], "invalid_m")

    def test_k_and_m_work_together(self):
        body = self.post(k="2", m="1").get_json()
        self.assertEqual(len(body["results"]), 2)
        self.assertIsInstance(body["candidate_count"], int)

    def test_provider_default_probes_can_be_overridden_per_request(self):
        app = self.build_app(with_results=False, probes=1)
        default = self.post(app=app, k="5").get_json()
        override = self.post(app=app, k="5", m="0").get_json()
        self.assertLess(override["candidate_count"], default["candidate_count"])

    def test_fixture_provider_keeps_its_four_keys_and_rejects_m(self):
        app = create_app()
        app.config["TESTING"] = True
        ok = self.post(app=app, image_id="ref-02", k="5")
        self.assertEqual(ok.status_code, 200)
        body = ok.get_json()
        self.assertEqual(set(body), {"request_id", "status", "source", "results"})
        zero = self.post(app=app, image_id="ref-02", k="5", m="0")
        self.assertEqual(zero.status_code, 200)
        nonzero = self.post(app=app, image_id="ref-02", k="5", m="1")
        self.assertEqual(nonzero.status_code, 400)
        self.assertEqual(nonzero.get_json()["error"]["code"], "invalid_m")

    def test_provider_variant_switches_the_retriever_cache(self):
        provider = LSHSearchProvider(self.index, extractor=ConstantExtractor(self.matrix[0]))
        first = provider.retriever_for(0)
        again = provider.retriever_for(0)
        other = provider.retriever_for(2)
        self.assertIs(first, again)
        self.assertIsNot(first, other)
        self.assertEqual(other.probes, 2)


# ---------------------------------------------------------------------------
# C-6-2: /api/experiments reads the CSV files
# ---------------------------------------------------------------------------


class ResultsDirectoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "results"
        self.ids = [OFFSET + index for index in range(IMAGES)]

    def tearDown(self):
        self._tmp.cleanup()

    def test_an_empty_results_directory_is_source_none(self):
        empty = Path(self._tmp.name) / "nothing"
        view = ResultsDirectory(empty)
        self.assertEqual(view.experiments_response(), {"source": "none", "runs": []})
        self.assertEqual(view.duplicates_response(),
                         {"source": "none", "clusters": [], "pairs": []})

    def test_metrics_and_experiment_csvs_become_runs(self):
        write_experiment_csvs(self.root)
        payload = ResultsDirectory(self.root).experiments_response()
        self.assertEqual(payload["source"], "results")
        self.assertEqual(payload["results_dir"], str(self.root))
        by_id = {run["run_id"]: run for run in payload["runs"]}
        self.assertEqual(sorted(by_id), ["e03", "e04_scale"],
                         "只读 metrics_/e??_/params_，notes.csv 必须被忽略")
        e03 = by_id["e03"]
        self.assertEqual(e03["name"], "E3 端到端 mAP 损失")
        self.assertEqual((e03["tier"], e03["status"]), ("S", "ok"))
        self.assertEqual(e03["rows"], 3)
        self.assertFalse(e03["truncated"])
        self.assertIn("lsh_map", e03["fields"])
        self.assertEqual(e03["data"][1]["m"], "1")
        self.assertEqual(by_id["e04_scale"]["name"], "E4 规模曲线")
        self.assertEqual(by_id["e04_scale"]["tier"], "S")
        self.assertEqual(by_id["e04_scale"]["data"][0]["records"], "32098")

    def test_rows_are_capped_and_marked_truncated(self):
        write_experiment_csvs(self.root, rows=MAX_ROWS_PER_RUN + 5)
        payload = ResultsDirectory(self.root).experiments_response()
        e03 = next(run for run in payload["runs"] if run["run_id"] == "e03")
        self.assertEqual(e03["rows"], MAX_ROWS_PER_RUN)
        self.assertTrue(e03["truncated"])

    def test_tier_comes_from_the_file_name_before_the_column(self):
        self.root.mkdir(parents=True)
        (self.root / "e99_probe_s.csv").write_text(
            "exp,tier,value\ne99,S,1\n", encoding="utf-8")
        payload = ResultsDirectory(self.root).experiments_response()
        self.assertEqual(payload["runs"][0]["tier"], "S")

    def test_duplicates_report_real_hamming_distance_and_threshold(self):
        write_cluster_artifacts(self.root, self.ids)
        payload = ResultsDirectory(self.root, tier="S").duplicates_response()
        self.assertEqual(payload["source"], "e11")
        self.assertEqual((payload["algo"], payload["tier"]), ("mih", "S"))
        self.assertAlmostEqual(payload["threshold"], 0.875)
        self.assertEqual(payload["hamming_threshold"], 8)
        self.assertEqual(payload["clusters_total"], 2, "单点簇不算近重复")
        self.assertEqual(payload["clusters_returned"], 2)
        sizes = [cluster["size"] for cluster in payload["clusters"]]
        self.assertEqual(sizes, [4, 3], "最大的簇排在最前")
        for pair in payload["pairs"]:
            self.assertIsInstance(pair["hamming_distance"], int)
            self.assertAlmostEqual(pair["threshold"], 0.875)
            self.assertEqual(pair["variant_type"], "pHash 汉明近重复")
            self.assertTrue(pair["left"]["thumbnail_url"].startswith("/media/lsh/"))
            self.assertEqual(pair["left"]["title"], pair["left"]["image_id"])
            self.assertEqual(int(pair["left"]["image_id"]) < int(pair["right"]["image_id"]), True)
        self.assertLessEqual(len(payload["pairs"]),
                             MAX_CLUSTERS * 4)
        for cluster in payload["clusters"]:
            self.assertGreaterEqual(cluster["size"], 2)
            self.assertLessEqual(len(cluster["members"]), 12)
            for member in cluster["members"]:
                self.assertRegex(member["thumbnail_url"], r"^/media/lsh/\d+\.jpg$")

    def test_pair_hamming_distance_matches_the_edge_file(self):
        write_cluster_artifacts(self.root, self.ids)
        payload = ResultsDirectory(self.root, tier="S").duplicates_response()
        for pair in payload["pairs"]:
            expected = round(64 * (1.0 - pair["score"]))
            self.assertEqual(pair["hamming_distance"], expected)

    def test_pairs_are_ordered_by_score_within_a_cluster(self):
        write_cluster_artifacts(self.root, self.ids)
        payload = ResultsDirectory(self.root, tier="S").duplicates_response()
        by_cluster = {}
        for pair in payload["pairs"]:
            by_cluster.setdefault(pair["cluster_id"], []).append(pair["score"])
        for scores in by_cluster.values():
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_mih_is_preferred_over_simhash_for_the_same_tier(self):
        write_cluster_artifacts(self.root, self.ids, algo="simhash", tier="s",
                                threshold=0.85)
        source = self.root / "edges_simhash_s.parquet"
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({
            "id_a": pa.array([self.ids[0]], pa.int64()),
            "id_b": pa.array([self.ids[1]], pa.int64()),
            "score": pa.array([0.91], pa.float64()),
            "distance": pa.array([None], pa.int64()),
        }), source)
        payload = ResultsDirectory(self.root, tier="S").duplicates_response()
        self.assertEqual(payload["algo"], "simhash")
        self.assertIsNone(payload["hamming_threshold"])
        self.assertIsNone(payload["pairs"][0]["hamming_distance"],
                          "余弦一族的 distance 列为空是契约规定的")
        self.assertEqual(payload["pairs"][0]["variant_type"], "SimHash 余弦近重复")

        write_cluster_artifacts(self.root, self.ids)
        preferred = ResultsDirectory(self.root, tier="S").duplicates_response()
        self.assertEqual(preferred["algo"], "mih")

    def test_the_payload_is_stable_between_two_reads(self):
        write_cluster_artifacts(self.root, self.ids)
        view = ResultsDirectory(self.root, tier="S")
        self.assertEqual(view.duplicates_response(), view.duplicates_response())

    def test_a_cluster_file_without_edges_is_ignored(self):
        write_cluster_artifacts(self.root, self.ids)
        (self.root / "edges_mih_s.parquet").unlink()
        payload = ResultsDirectory(self.root, tier="S").duplicates_response()
        self.assertEqual(payload["source"], "none")


# ---------------------------------------------------------------------------
# C-6 through HTTP
# ---------------------------------------------------------------------------


class ResultViewsHttpTest(HttpFixture):
    def setUp(self):
        self.app = self.build_app(with_results=True)

    def fixture_app(self, results_dir=None):
        app = build_app("fixture", self.out_dir, results_dir=results_dir)
        self.addCleanup(app.extensions["image_catalog"].lsh_index.close)
        return app

    def get_json(self, path):
        with self.app.test_client().get(path) as response:
            self.addCleanup(response.close)
            self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
            return response.get_json()

    def test_experiments_endpoint_returns_real_runs(self):
        payload = self.get_json("/api/experiments")
        self.assertEqual(payload["source"], "results")
        run_ids = [run["run_id"] for run in payload["runs"]]
        self.assertEqual(run_ids, ["e03", "e04_scale"])
        self.assertTrue(all(isinstance(run["data"], list) for run in payload["runs"]))

    def test_duplicates_endpoint_returns_clusters_with_real_numbers(self):
        payload = self.get_json("/api/duplicates")
        self.assertEqual(payload["source"], "e11")
        self.assertEqual(len(payload["clusters"]), 2)
        self.assertTrue(payload["pairs"])
        self.assertTrue(all(isinstance(pair["hamming_distance"], int)
                            for pair in payload["pairs"]))
        self.assertGreaterEqual(len({pair["cluster_id"] for pair in payload["pairs"]}), 1)

    def test_the_api_client_accepts_the_payload_shapes(self):
        """Mirror the JS validators: required keys present, optional ones well typed."""
        duplicates = self.get_json("/api/duplicates")
        for pair in duplicates["pairs"]:
            for key in ("pair_id", "label", "variant_type"):
                self.assertTrue(isinstance(pair[key], str) and pair[key])
            for side in ("left", "right"):
                for key in ("image_id", "title", "thumbnail_url"):
                    self.assertTrue(isinstance(pair[side][key], str) and pair[side][key])
            for key in ("hamming_distance", "threshold"):
                self.assertTrue(pair[key] is None or isinstance(pair[key], (int, float)))
        for cluster in duplicates["clusters"]:
            self.assertIsInstance(cluster["size"], int)
            self.assertGreaterEqual(cluster["size"], 2)
            self.assertTrue(cluster["members"])
        experiments = self.get_json("/api/experiments")
        for run in experiments["runs"]:
            self.assertIsInstance(run, dict)

    def test_a_fresh_checkout_keeps_the_frozen_fixture_responses(self):
        app = create_app()
        app.config["TESTING"] = True
        client = app.test_client()
        for endpoint, name in (("/api/duplicates", "duplicates.json"),
                               ("/api/experiments", "experiments.json")):
            with self.subTest(endpoint=endpoint):
                with client.get(endpoint) as response:
                    self.addCleanup(response.close)
                    expected = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
                    self.assertEqual(response.get_json(), expected)

    def test_results_dir_without_an_index_dir_is_refused(self):
        with self.assertRaises(SystemExit) as caught:
            build_app("lsh", None, 0, self.root / "results")
        self.assertIn("--index-dir", str(caught.exception))

    def test_index_dir_alone_still_serves_the_fixture_provider(self):
        app = self.fixture_app()
        self.assertIsInstance(app.extensions["search_provider"], FixtureSearchProvider)
        self.assertIsNone(app.extensions["image_catalog"].results)

    def test_results_dir_turns_the_read_views_on(self):
        write_cluster_artifacts(self.root / "results", self.ids)
        write_experiment_csvs(self.root / "results")
        app = self.fixture_app(self.root / "results")
        self.assertIsInstance(app.extensions["search_provider"], FixtureSearchProvider)
        catalog = app.extensions["image_catalog"]
        self.assertEqual(catalog.results.root, self.root / "results")
        self.assertEqual(catalog.duplicates_response()["source"], "e11")
        self.assertEqual(catalog.experiments_response()["source"], "results")

    def test_index_and_results_dirs_together_serve_both(self):
        """``--index-dir`` + ``--results-dir`` with the fixture provider (no model load)."""
        write_cluster_artifacts(self.root / "results", self.ids)
        write_experiment_csvs(self.root / "results")
        app = self.fixture_app(self.root / "results")
        catalog = app.extensions["image_catalog"]
        self.assertEqual(catalog.results.root, self.root / "results")
        with app.test_client().get("/media/lsh/%d.jpg" % self.ids[0]) as response:
            self.addCleanup(response.close)
            self.assertEqual(response.status_code, 200)

    def test_unknown_provider_is_refused_before_the_index_is_opened(self):
        with self.assertRaises(SystemExit):
            build_app("nope", self.out_dir, 0, self.root / "results")

    def test_lsh_provider_carries_the_results_directory_too(self):
        """The real path builds the same catalog; only the model load is skipped."""
        write_cluster_artifacts(self.root / "results", self.ids)
        provider, catalog = build_lsh_provider(
            self.out_dir, extractor=ConstantExtractor(self.matrix[0]),
            results=ResultsDirectory(self.root / "results", tier="S",
                                     thumbnail_url=self.index.thumbnail_url),
        )
        self.addCleanup(catalog.lsh_index.close)
        self.assertIsInstance(provider, LSHSearchProvider)
        self.assertEqual(catalog.duplicates_response()["source"], "e11")

    def test_cluster_thumbnails_are_served_by_the_catalog(self):
        write_cluster_artifacts(self.root / "results", self.ids)
        write_experiment_csvs(self.root / "results")
        app = self.fixture_app(self.root / "results")
        payload = app.extensions["image_catalog"].duplicates_response()
        url = payload["clusters"][0]["members"][0]["thumbnail_url"]
        with app.test_client().get(url) as response:
            self.addCleanup(response.close)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "image/jpeg")

    def test_result_catalog_keeps_the_repo_media(self):
        write_cluster_artifacts(self.root / "results", self.ids)
        catalog = ResultCatalog(ResultsDirectory(self.root / "results", tier="S"))
        self.assertEqual(catalog.duplicates_response()["source"], "e11")
        resource = catalog.media_resource("ref-02.png")
        self.assertIsNotNone(resource, "仓库样例媒体必须仍然可读")
        self.assertEqual(catalog.media_resource("lsh/1.jpg"), None)


# ---------------------------------------------------------------------------
# Templates and static assets stay in step with the script
# ---------------------------------------------------------------------------


class TemplateConsistencyTest(unittest.TestCase):
    def read(self, relative):
        return (ROOT / relative).read_text(encoding="utf-8")

    def test_every_id_the_script_looks_up_exists_in_the_template(self):
        """A typo in getElementById is invisible until the page breaks."""
        script = self.read("demo/static/js/app.js")
        template = self.read("demo/templates/index.html")
        referenced = set(re.findall(r'getElementById\("([^"]+)"\)', script))
        declared = set(re.findall(r'id="([^"]+)"', template))
        self.assertTrue(referenced, "app.js 应当用 getElementById 查元素")
        self.assertEqual(sorted(referenced - declared), [],
                         "app.js 引用了模板里不存在的 id")

    def test_the_m_slider_offers_the_three_contract_values(self):
        template = self.read("demo/templates/index.html")
        for value in ("0", "1", "2"):
            self.assertIn(f'data-m="{value}"', template)
        self.assertIn("多探针 m", template)

    def test_the_chart_canvases_exist_and_the_vendor_bundle_is_shipped(self):
        template = self.read("demo/templates/index.html")
        for chart in ("chartE2", "chartE3", "chartE4", "chartE5", "chartE11"):
            self.assertIn(f'id="{chart}"', template)
        self.assertIn("/static/js/vendor/echarts.min.js", template)
        bundle = ROOT / "demo/static/js/vendor/echarts.min.js"
        self.assertTrue(bundle.is_file(), "缺少本地 ECharts 包（离线机器也要能画图）")
        self.assertGreater(bundle.stat().st_size, 500_000)
        self.assertIn("echarts", bundle.read_text(encoding="utf-8", errors="ignore")[:200_000])

    def test_cluster_section_ships_hidden_until_real_results_arrive(self):
        template = self.read("demo/templates/index.html")
        self.assertRegex(template, r'id="dupClusterSection"[^>]*hidden')

    def test_the_script_sends_m_only_when_it_was_chosen(self):
        script = self.read("demo/static/js/api_client.js")
        self.assertIn('Number.isInteger(m)', script)
        self.assertIn('body.append("m", String(m))', script)


class ChartSelectionTest(unittest.TestCase):
    """The dashboard picks its tables by column name; that must hit the real CSVs.

    This is the regression for the E5 chart coming out blank: the script used to
    look tables up by ``run_id`` prefix, so ``e05_cpu_probe.csv`` (which starts
    with ``e05_`` and has no ``speedup``/``partitions`` columns) shadowed
    ``e05_parallelism_s.csv`` and every plotted point became ``null``.  Selecting
    by the columns the chart actually reads makes that impossible -- and this test
    reproduces the browser's selection rule in Python against the committed
    ``results/`` tree, so a missing column fails here instead of on screen.
    """

    IDENTITY_COLUMNS = {"algo", "workers", "partitions", "label", "b", "r", "m",
                        "threshold", "feature", "tier"}

    def read(self, relative):
        return (ROOT / relative).read_text(encoding="utf-8")

    @staticmethod
    def pick(runs, required, prefer):
        """Mirror of ``findRun`` in app.js: first table holding every column."""
        candidates = [run for run in runs
                      if run.get("data") and set(required) <= set(run.get("fields") or ())]
        for prefix in prefer:
            for run in candidates:
                if run["run_id"] == prefix or run["run_id"].startswith(prefix + "_"):
                    return run
        return candidates[0] if candidates else None

    def charts(self):
        script = self.read("demo/static/js/app.js")
        found = re.findall(
            r"rowsOf\(\s*runs,\s*\[([^\]]*)\](?:\s*,\s*\[([^\]]*)\])?\s*,?\s*\)",
            script, re.DOTALL)
        return [(re.findall(r'"([^"]+)"', required), re.findall(r'"([^"]+)"', prefer or ""))
                for required, prefer in found]

    def test_the_script_declares_one_selection_per_plotted_series_group(self):
        self.assertEqual(len(self.charts()), 6,
                         "E2 两条曲线 + E3 + E4 + E5 + E11 共 6 处选表")

    def test_every_chart_finds_a_table_with_the_columns_it_reads(self):
        runs = ResultsDirectory(ROOT / "results").experiments_response()["runs"]
        self.assertTrue(runs, "results/ 里应当有已提交的实验 CSV")
        for required, prefer in self.charts():
            with self.subTest(required=required, prefer=prefer):
                run = self.pick(runs, required, prefer)
                self.assertIsNotNone(run, f"没有表同时含列 {required}")

    def test_the_plotted_columns_actually_carry_numbers(self):
        runs = ResultsDirectory(ROOT / "results").experiments_response()["runs"]
        for required, prefer in self.charts():
            run = self.pick(runs, required, prefer)
            self.assertIsNotNone(run)
            for field in required:
                if field in self.IDENTITY_COLUMNS:
                    continue
                with self.subTest(table=run["file"], field=field):
                    values = []
                    for row in run["data"]:
                        raw = row.get(field, "")
                        if raw not in ("", None):
                            values.append(float(raw))
                    self.assertTrue(values, f"{run['file']} 的 {field} 列全空，图会画不出来")

    def test_e5_reads_the_parallelism_table_not_the_cpu_probe(self):
        runs = ResultsDirectory(ROOT / "results").experiments_response()["runs"]
        run = self.pick(runs, ["algo", "workers", "partitions", "speedup", "efficiency"],
                        ["e05_parallelism"])
        self.assertEqual(run["file"], "e05_parallelism_s.csv")
        self.assertNotEqual(run["file"], "e05_cpu_probe.csv")
        partitions = {row["partitions"] for row in run["data"]}
        self.assertEqual(partitions, {"4", "8", "16", "32"})
        speedups = {float(row["speedup"]) for row in run["data"]}
        self.assertIn(1.0, speedups)

    def test_the_cpu_probe_table_still_reaches_the_table_view(self):
        runs = ResultsDirectory(ROOT / "results").experiments_response()["runs"]
        self.assertIn("e05_cpu_probe", {run["run_id"] for run in runs})


class ChartAxisTest(unittest.TestCase):
    """Two families swept on different grids must not share one category axis.

    E11's simhash rows sit at τ 0.75/0.80/0.85/0.90 and the pHash-MIH rows at
    0.875/0.90625/0.9375 -- **no threshold in common**.  Plotting both on the union
    category axis wrote a ``null`` for every empty slot, so ECharts broke each line
    into pieces and the chart looked like it had missing measurements.  The series
    now carry their own ``[x, y]`` pairs on a value axis; these checks pin both the
    data fact and the drawing rule.
    """

    def rows(self, name):
        with (ROOT / "results" / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def script(self):
        return (ROOT / "demo/static/js/app.js").read_text(encoding="utf-8")

    def test_the_two_families_have_disjoint_threshold_grids(self):
        grids: dict[str, set[str]] = {}
        for row in self.rows("e11_cc_s.csv"):
            grids.setdefault(row["algo"], set()).add(row["threshold"])
        self.assertEqual(sorted(grids), ["mih", "simhash"])
        self.assertTrue(all(grids.values()))
        shared = set.intersection(*grids.values())
        self.assertEqual(shared, set(),
                         "两族的 τ 网格不相交：共用分类轴必然产生空档，必须按各自点对画")

    def test_e2_measured_grid_is_fully_covered_by_the_theory_grid(self):
        """E2 can keep a category axis:实测的 (b,r) 与理论网格一一对上，没有空档。"""
        measured = {(row["b"], row["r"]) for row in self.rows("e02_measured_s.csv")
                    if row["m"] == "0"}
        theory = {(row["b"], row["r"]) for row in self.rows("params_grid_s.csv")}
        self.assertTrue(measured)
        self.assertEqual(measured - theory, set(), "实测有、理论没有的 (b,r) 会画成空点")
        self.assertEqual(theory - measured, set())

    def test_every_e5_group_covers_the_same_partitions(self):
        groups: dict[str, set[str]] = {}
        for row in self.rows("e05_parallelism_s.csv"):
            groups.setdefault(f"{row['algo']}·{row['workers']}w", set()).add(row["partitions"])
        self.assertTrue(groups)
        first = next(iter(groups.values()))
        for name, partitions in groups.items():
            with self.subTest(group=name):
                self.assertEqual(partitions, first)

    def test_threshold_and_partition_charts_use_per_series_points(self):
        script = self.script()
        self.assertIn("function pointsOf(", script)
        self.assertEqual(script.count('pointsOf(groupRows, "'), 4,
                         "E5 的加速比/效率与 E11 的纯度/轮数，共 4 条线按各自点对画")
        self.assertGreaterEqual(script.count('xAxis: { type: "value"'), 2,
                                "E5 与 E11 必须是数值轴")
        self.assertNotIn("connectNulls", script,
                         "不能靠 connectNulls 把空档接起来掩盖网格不一致")
        for stale in ("byThreshold", "byPartition"):
            self.assertNotIn(stale, script, f"{stale} 是共享分类轴的遗迹，必须移除")

    def test_e11_series_are_built_from_each_family_rows(self):
        script = self.script()
        for field in ("purity_multi", "iterations"):
            self.assertIn(f'pointsOf(groupRows, "threshold", "{field}")', script)
        self.assertIn('xAxis: { type: "value", name: "相似度阈值 τ"', script)


if __name__ == "__main__":
    unittest.main()
