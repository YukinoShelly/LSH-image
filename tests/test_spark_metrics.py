"""B-7 cost accounting: the REST/eventLog readers and the 16.5 writer.

Two things are worth testing separately and they need different techniques:

* the **contract** -- ``UNIFIED_FIELDS`` is parsed straight out of handbook
  §16.5, so the test fails the moment the module and the handbook disagree;
* the **accounting** -- Spark's counters are cumulative for the whole
  application, so the interesting behaviour is the subtraction between two
  snapshots, and the trap is that ``Remote Bytes Read`` is 0 whenever executors
  read their own shuffle blocks off local disk.  The event-log fixture below is
  shaped exactly like the real E3 application, where remote was 0 and local was
  843 MB.

No Spark context and no network are involved: the REST client is injected.
"""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import spark_metrics
from eval.spark_metrics import (
    COST_FIELDS,
    MERGE_KEY,
    StageMetrics,
    StageRecorder,
    UNIFIED_FIELDS,
    collect_stage_metrics,
    merge_key,
    read_event_log_costs,
    write_unified_csv,
)

HANDBOOK = ROOT / "docs" / "LSH图像检索-开发手册v3.0.md"


def handbook_unified_fields() -> list[str]:
    """The 16.5 header exactly as the handbook spells it."""
    text = HANDBOOK.read_text(encoding="utf-8")
    start = text.index("### 16.5")
    block = text.index("```text", start) + len("```text")
    end = text.index("```", block)
    blob = text[block:end].replace("\n", " ")
    return [part.strip() for part in blob.split(",") if part.strip()]


def pinned_header() -> list[str]:
    """The copy ``tests/test_results_naming.py`` pins, loaded without a package."""
    path = Path(__file__).with_name("test_results_naming.py")
    spec = importlib.util.spec_from_file_location("_pinned_results_naming", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNIFIED_FIELDS


def stage(stage_id, *, tasks=8, run_ms=1000, read=0, write=0, spilled=0, attempt=0,
          status="COMPLETE", completed=None):
    return {
        "stageId": stage_id,
        "attemptId": attempt,
        "status": status,
        "numTasks": tasks,
        "numCompleteTasks": tasks if completed is None else completed,
        "numFailedTasks": 0,
        "executorRunTime": run_ms,
        "shuffleReadBytes": read,
        "shuffleWriteBytes": write,
        "memoryBytesSpilled": spilled,
        "diskBytesSpilled": 0,
    }


def write_event_log(directory: Path, app_id: str, tasks) -> Path:
    """Write a minimal but structurally faithful Spark event log."""
    path = directory / app_id
    lines = [{"Event": "SparkListenerApplicationStart", "App ID": app_id}]
    stages_seen = set()
    for index, task in enumerate(tasks):
        stage_id = index // 2
        if stage_id not in stages_seen:
            stages_seen.add(stage_id)
            lines.append({"Event": "SparkListenerStageSubmitted",
                          "Stage Info": {"Stage ID": stage_id}})
        lines.append({
            "Event": "SparkListenerTaskEnd",
            "Stage ID": stage_id,
            "Task End Reason": {"Reason": task.get("reason", "Success")},
            "Task Metrics": {
                "Executor Run Time": task.get("run_ms", 100),
                "Memory Bytes Spilled": task.get("memory", 0),
                "Disk Bytes Spilled": task.get("disk", 0),
                "Shuffle Read Metrics": {
                    "Remote Bytes Read": task.get("remote", 0),
                    "Local Bytes Read": task.get("local", 0),
                    "Remote Bytes Read To Disk": task.get("to_disk", 0),
                },
                "Shuffle Write Metrics": {
                    "Shuffle Bytes Written": task.get("write", 0),
                },
            },
        })
    for stage_id in stages_seen:
        lines.append({"Event": "SparkListenerStageCompleted",
                      "Stage Info": {"Stage ID": stage_id}})
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


class ContractTest(unittest.TestCase):
    def test_unified_fields_match_handbook_16_5(self):
        self.assertEqual(UNIFIED_FIELDS, handbook_unified_fields())

    def test_results_naming_test_pins_the_same_header(self):
        self.assertEqual(pinned_header(), UNIFIED_FIELDS)

    def test_cost_columns_that_belong_in_the_csv_are_in_the_header(self):
        self.assertTrue({"stage_time_s", "shuffle_read_bytes", "shuffle_write_bytes"}
                        <= set(UNIFIED_FIELDS))

    def test_sidecar_only_counters_stay_out_of_the_csv(self):
        """16.5 没有 numTasks / executorRunTime 的列；它们进 sidecar，不擅自加列。"""
        self.assertEqual({"num_tasks", "executor_run_ms"} & set(UNIFIED_FIELDS), set())
        self.assertTrue({"num_tasks", "executor_run_ms"} <= set(COST_FIELDS))

    def test_merge_key_fields_exist_in_the_header(self):
        self.assertTrue(set(MERGE_KEY) <= set(UNIFIED_FIELDS), MERGE_KEY)


class StageMetricsTest(unittest.TestCase):
    def test_sums_every_stage(self):
        totals = StageMetrics.from_stages([stage(0, write=1000), stage(1, read=800, tasks=4)])
        self.assertEqual(totals.num_tasks, 12)
        self.assertEqual(totals.shuffle_write_bytes, 1000)
        self.assertEqual(totals.shuffle_read_bytes, 800)
        self.assertEqual(totals.stages, 2)

    def test_retried_attempt_is_counted_separately(self):
        """A retry really did cost its shuffle twice; hiding it understates skew."""
        same_stage = [stage(3, write=100), stage(3, write=900, attempt=1)]
        totals = StageMetrics.from_stages(same_stage)
        self.assertEqual(totals.shuffle_write_bytes, 1000)
        self.assertEqual(totals.stages, 2)

    def test_identical_attempts_are_deduplicated(self):
        totals = StageMetrics.from_stages([stage(3, write=100), stage(3, write=100)])
        self.assertEqual(totals.shuffle_write_bytes, 100)
        self.assertEqual(totals.stages, 1)

    def test_skipped_stages_do_not_inflate_the_task_count(self):
        """REST lists cached-subtree stages that never ran; the event log does not.

        Reproduced live: 14 REST entries against 11 event-log attempts, 112 planned
        tasks against 88 executed ones, with shuffle bytes identical.  Only the
        task count is affected, which is why the byte totals cannot expose this.
        """
        totals = StageMetrics.from_stages([
            stage(0, write=100),
            stage(1, write=100),
            stage(2, status="SKIPPED", completed=0),
        ])
        self.assertEqual(totals.num_tasks, 16, "跳过的 stage 不该计入任务数")
        self.assertEqual(totals.stages, 2)
        self.assertEqual(totals.skipped_stages, 1)
        self.assertEqual(totals.shuffle_write_bytes, 200, "字节不受影响")

    def test_a_skipped_stage_contributes_nothing_but_its_counter(self):
        totals = StageMetrics.from_stages([stage(7, status="SKIPPED", completed=0,
                                                 write=999, run_ms=500)])
        self.assertEqual(totals.num_tasks, 0)
        self.assertEqual(totals.shuffle_write_bytes, 0)
        self.assertEqual(totals.executor_run_ms, 0)
        self.assertEqual(totals.skipped_stages, 1)

    def test_subtraction_is_the_slice_cost(self):
        before = StageMetrics.from_stages([stage(0, write=1000, tasks=8)])
        after = StageMetrics.from_stages([stage(0, write=1000, tasks=8),
                                         stage(1, write=500, read=500, tasks=8)])
        delta = after - before
        self.assertEqual(delta.shuffle_write_bytes, 500)
        self.assertEqual(delta.shuffle_read_bytes, 500)
        self.assertEqual(delta.num_tasks, 8)
        self.assertEqual(delta.stages, 1)

    def test_subtraction_clamps_at_zero_when_history_is_lost(self):
        """The UI keeps a bounded stage history; a shrinking counter must not go negative."""
        delta = StageMetrics.from_stages([stage(0, write=10)]) - \
            StageMetrics.from_stages([stage(0, write=99)])
        self.assertEqual(delta.shuffle_write_bytes, 0)
        self.assertEqual(delta.num_tasks, 0)


class EventLogTest(unittest.TestCase):
    def test_shuffle_read_sums_remote_and_local(self):
        """The E3 shape: remote 0, local 843 MB -- summing remote alone says zero."""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_event_log(directory, "app-20261214124031-0023", [
                {"local": 500, "write": 300, "run_ms": 700},
                {"local": 343, "write": 200, "run_ms": 300},
            ])
            totals = read_event_log_costs("app-20261214124031-0023", directory)
        self.assertEqual(totals.shuffle_read_bytes, 843)
        self.assertEqual(totals.shuffle_write_bytes, 500)
        self.assertEqual(totals.executor_run_ms, 1000)
        self.assertEqual(totals.num_tasks, 2)
        self.assertEqual(totals.num_complete_tasks, 2)
        self.assertEqual(totals.stages, 1)

    def test_remote_bytes_read_to_disk_is_not_added_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_event_log(directory, "app-x", [{"remote": 400, "local": 100, "to_disk": 400}])
            totals = read_event_log_costs("app-x", directory)
        self.assertEqual(totals.shuffle_read_bytes, 500)

    def test_failed_tasks_are_counted_but_not_as_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_event_log(directory, "app-y", [
                {"write": 10}, {"write": 0, "reason": "FetchFailed"},
            ])
            totals = read_event_log_costs("app-y", directory)
        self.assertEqual(totals.num_tasks, 2)
        self.assertEqual(totals.num_complete_tasks, 1)
        self.assertEqual(totals.num_failed_tasks, 1)

    def test_spill_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_event_log(directory, "app-z", [{"memory": 7, "disk": 5}])
            totals = read_event_log_costs("app-z", directory)
        self.assertEqual(totals.memory_spilled_bytes, 7)
        self.assertEqual(totals.disk_spilled_bytes, 5)

    def test_missing_log_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                read_event_log_costs("app-absent", Path(tmp))


class FakeRest:
    """Stands in for the REST client so the recorder can be tested offline.

    Each ``/stages`` call hands out the next snapshot, which is what a recorder
    sees: one read at ``start``, one at ``finish``, repeated per configuration.
    """

    def __init__(self, snapshots, app_id="app-TEST"):
        self.snapshots = list(snapshots)
        self.app_id = app_id
        self.index = 0
        self.urls = []

    def __call__(self, url, timeout):
        self.urls.append(url)
        if url.endswith("/api/v1/applications"):
            return [{"id": self.app_id}, {"id": "app-OTHER"}]
        if "/stages" in url:
            entry = self.snapshots[min(self.index, len(self.snapshots) - 1)]
            self.index += 1
            return entry
        raise AssertionError(f"unexpected URL {url}")


class StageRecorderTest(unittest.TestCase):
    def test_rest_delta_costs_one_slice(self):
        fake = FakeRest([
            [stage(0, write=1000)],
            [stage(0, write=1000), stage(1, write=500, read=500)],
        ])
        recorder = StageRecorder(None, url="http://fake", app_id="app-TEST")
        with mock.patch.object(spark_metrics, "_fetch_json", fake):
            self.assertIsNotNone(recorder.start())
            cost = recorder.finish()
        self.assertEqual(cost["source"], "rest")
        self.assertEqual(cost["shuffle_write_bytes"], 500)
        self.assertEqual(cost["shuffle_read_bytes"], 500)
        self.assertEqual(cost["num_tasks"], 8)
        self.assertIsInstance(cost["stage_time_s"], float)

    def test_recorder_is_reusable_across_configurations(self):
        fake = FakeRest([
            [stage(0, write=100)],
            [stage(0, write=100), stage(1, write=100)],
            [stage(0, write=100), stage(1, write=100), stage(2, write=700)],
            [stage(0, write=100), stage(1, write=100), stage(2, write=700), stage(3, write=700)],
        ])
        recorder = StageRecorder(None, url="http://fake", app_id="app-TEST")
        with mock.patch.object(spark_metrics, "_fetch_json", fake):
            recorder.start()
            first = recorder.finish()
            recorder.start()
            second = recorder.finish()
        self.assertEqual(first["shuffle_write_bytes"], 100)
        self.assertEqual(second["shuffle_write_bytes"], 700,
                         "第二次测量的基线必须包含前一次的 stage，否则 100+100+700+700 会重复计数")

    def test_no_context_degrades_to_blanks_and_keeps_wall_clock(self):
        recorder = StageRecorder(None)
        self.assertFalse(recorder.available())
        recorder.start()
        cost = recorder.finish()
        self.assertIsNone(cost["source"])
        self.assertIsNone(cost["shuffle_read_bytes"])
        self.assertIsNotNone(cost["stage_time_s"], "本地墙钟永远可测，不该丢")
        self.assertTrue(cost["notes"])

    def test_event_log_fallback_is_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_event_log(directory, "app-TEST", [{"local": 900, "write": 400}])

            silent = StageRecorder(None, app_id="app-TEST", event_log_dir=directory)
            silent.start()
            self.assertIsNone(silent.finish()["source"])

            opted_in = StageRecorder(None, app_id="app-TEST", event_log_dir=directory,
                                     allow_app_wide=True)
            opted_in.start()
            cost = opted_in.finish()
        self.assertEqual(cost["source"], "eventlog")
        self.assertTrue(cost["app_wide"], "应用级总量必须标注，不能冒充单配置成本")
        self.assertEqual(cost["shuffle_read_bytes"], 900)

    def test_ui_that_does_not_know_the_app_is_not_used(self):
        def fetch(url, timeout):
            return [{"id": "app-SOMEBODY-ELSE"}]

        recorder = StageRecorder(None, url="http://fake", app_id="app-TEST")
        with mock.patch.object(spark_metrics, "_fetch_json", fetch):
            self.assertFalse(recorder.available())

    def test_transport_failure_during_finish_does_not_raise(self):
        """采集器不能终止实验：UI 中途失联只能是降级，不是异常。"""
        calls = {"count": 0}

        def fetch(url, timeout):
            calls["count"] += 1
            if url.endswith("/api/v1/applications"):
                return [{"id": "app-TEST"}]
            if calls["count"] <= 2:                # start(): discovery + first snapshot
                return [stage(0, write=10)]
            raise urllib.error.URLError("connection reset by peer")

        recorder = StageRecorder(None, url="http://fake", app_id="app-TEST")
        with mock.patch.object(spark_metrics, "_fetch_json", fetch):
            recorder.start()
            cost = recorder.finish()
        self.assertIsNone(cost["source"])
        self.assertIsNone(cost["shuffle_write_bytes"])
        self.assertIsNotNone(cost["stage_time_s"], "本地墙钟仍然可测")
        self.assertTrue(any("REST" in note for note in cost["notes"]))

    def test_a_startup_race_is_retried_instead_of_blanking_the_columns(self):
        """全新 SparkContext 的第一次基线快照可能撞上 UI 还没就绪。

        E10 的第一个点在两次运行里都因此变成 ``cost_source=None``：时间还在，但
        Shuffle 字节与 task 数全空。重试把这处竞态变成一次正常测量。
        """
        seen = {"stages": 0}

        def fetch(url, timeout):
            if url.endswith("/api/v1/applications"):
                return [{"id": "app-TEST"}]
            seen["stages"] += 1
            if seen["stages"] <= 2:                # first baseline attempt fails twice
                raise urllib.error.URLError("Connection refused")
            return [stage(0, write=10 * seen["stages"])]

        recorder = StageRecorder(None, url="http://fake", app_id="app-TEST",
                                 snapshot_attempts=3, snapshot_delay=0.01)
        with mock.patch.object(spark_metrics, "_fetch_json", fetch):
            baseline = recorder.start()
            cost = recorder.finish()
        self.assertIsNotNone(baseline, "重试后基线应当取到")
        self.assertEqual(cost["source"], "rest")
        self.assertEqual(cost["shuffle_write_bytes"], 10, "取到的是两次快照的差值")
        self.assertEqual(cost["notes"], [])
        self.assertEqual(seen["stages"], 4, "两次失败 + 一次成功 + finish 一次")

    def test_the_retry_gives_up_and_degrades(self):
        def fetch(url, timeout):
            if url.endswith("/api/v1/applications"):
                return [{"id": "app-TEST"}]
            raise urllib.error.URLError("Connection refused")

        recorder = StageRecorder(None, url="http://fake", app_id="app-TEST",
                                 snapshot_attempts=2, snapshot_delay=0.01)
        with mock.patch.object(spark_metrics, "_fetch_json", fetch):
            self.assertIsNone(recorder.start())
            cost = recorder.finish()
        self.assertIsNone(cost["source"])
        self.assertIsNone(cost["shuffle_write_bytes"])


class UnifiedCsvTest(unittest.TestCase):
    def test_writes_the_contract_header_with_lf(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics_e99.csv"
            write_unified_csv(path, [{"exp": "e99", "tier": "S", "algo": "simhash",
                                      "b": 128, "r": 10, "m": 0, "lsh_map": 0.87}])
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, "CRLF 会让每次重跑都变成整文件 diff")
            with path.open(encoding="utf-8", newline="") as handle:
                header = handle.readline().strip().split(",")
            self.assertEqual(header, UNIFIED_FIELDS)

    def test_merge_replaces_one_key_and_keeps_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics_e99.csv"
            write_unified_csv(path, [
                {"exp": "e99", "tier": "S", "algo": "simhash", "b": 128, "r": 10, "m": 0,
                 "lsh_map": 0.80},
                {"exp": "e99", "tier": "M", "algo": "simhash", "b": 128, "r": 10, "m": 0,
                 "lsh_map": 0.81},
            ])
            write_unified_csv(path, [
                {"exp": "e99", "tier": "s", "algo": "simhash", "b": "128", "r": 10.0, "m": 0,
                 "lsh_map": 0.90},
            ])
            with path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2, "同一配置只该留一行（tier 大小写与数值类型都要归一）")
        by_tier = {row["tier"]: row for row in rows}
        self.assertEqual(by_tier["S"]["lsh_map"], "0.9")
        self.assertEqual(by_tier["M"]["lsh_map"], "0.81")

    def test_missing_fields_are_blank_not_zero(self):
        """16.5: 不适用的字段留空，不填 0。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics_e99.csv"
            write_unified_csv(path, [{"exp": "e99", "tier": "S", "lsh_map": 0.5}])
            with path.open(encoding="utf-8", newline="") as handle:
                row = next(iter(csv.DictReader(handle)))
        self.assertEqual(row["shuffle_read_bytes"], "")
        self.assertEqual(row["brute_map"], "")

    def test_merge_key_normalises_numbers_and_tier(self):
        self.assertEqual(merge_key({"exp": "e03", "tier": "s", "algo": "simhash",
                                    "feature": "dinov2", "b": "128", "r": 10, "m": 0.0}),
                         merge_key({"exp": "e03", "tier": "S", "algo": "simhash",
                                    "feature": "dinov2", "b": 128, "r": "10", "m": "0"}))


class CollectStageMetricsTest(unittest.TestCase):
    def _cost(self, **overrides):
        cost = {field: None for field in COST_FIELDS}
        cost.update({"stage_time_s": 12.5, "shuffle_read_bytes": 1000,
                     "shuffle_write_bytes": 2000, "num_tasks": 16,
                     "executor_run_ms": 4000, "source": "rest", "app_id": "app-TEST",
                     "app_wide": False, "notes": []})
        cost.update(overrides)
        return cost

    def test_writes_row_and_sidecar(self):
        params = {"tier": "S", "algo": "simhash", "feature": "dinov2",
                  "b": 128, "r": 10, "m": 0, "lsh_map": 0.87}
        with tempfile.TemporaryDirectory() as tmp:
            result = collect_stage_metrics("e99", params, cost=self._cost(), results_dir=tmp)
            with result["path"].open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            sidecar = json.loads(result["sidecar"].read_text(encoding="utf-8"))
        self.assertEqual(result["path"].name, "metrics_e99.csv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["exp"], "e99")
        self.assertEqual(rows[0]["shuffle_write_bytes"], "2000")
        self.assertEqual(rows[0]["stage_time_s"], "12.5")
        self.assertEqual(sidecar[0]["source"], "rest")
        self.assertEqual(sidecar[0]["cost"]["num_tasks"], 16)

    def test_experiment_owned_stage_time_wins(self):
        """E3 measures its own wall clock; Spark's number must not overwrite it."""
        params = {"tier": "S", "algo": "simhash", "b": 128, "r": 10, "m": 0,
                  "stage_time_s": "101.5"}
        with tempfile.TemporaryDirectory() as tmp:
            result = collect_stage_metrics("e99", params, cost=self._cost(), results_dir=tmp)
        self.assertEqual(result["row"]["stage_time_s"], "101.5")
        self.assertEqual(result["row"]["shuffle_write_bytes"], 2000)

    def test_unavailable_cost_leaves_blanks(self):
        params = {"tier": "S", "algo": "simhash", "b": 128, "r": 10, "m": 0}
        with tempfile.TemporaryDirectory() as tmp:
            result = collect_stage_metrics(
                "e99", params, cost={"stage_time_s": 3.0, "source": None}, results_dir=tmp)
        self.assertEqual(result["row"]["stage_time_s"], 3.0)
        self.assertIsNone(result["row"]["shuffle_read_bytes"])

    def test_sidecar_is_rewritten_not_appended_per_key(self):
        params = {"tier": "S", "algo": "simhash", "b": 128, "r": 10, "m": 0}
        with tempfile.TemporaryDirectory() as tmp:
            collect_stage_metrics("e99", params, cost=self._cost(), results_dir=tmp)
            collect_stage_metrics("e99", params,
                                  cost=self._cost(shuffle_write_bytes=9999), results_dir=tmp)
            result = collect_stage_metrics("e99", params, cost=self._cost(), results_dir=tmp)
            sidecar = json.loads(result["sidecar"].read_text(encoding="utf-8"))
        self.assertEqual(len(sidecar), 1)
        self.assertEqual(sidecar[0]["cost"]["shuffle_write_bytes"], 2000)


if __name__ == "__main__":
    unittest.main()
