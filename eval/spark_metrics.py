"""Spark cost accounting -- task B-7 of handbook v3.0 section 14.

Contract of B-7:

    ==========  =====================================================================
    输出        ``collect_stage_metrics(exp_name, params)`` 追加到
                ``results/metrics_<exp>.csv``
    要求        通过 REST API（``:4040``）或 eventLog 读取 numTasks、
                executorRunTime、shuffleReadBytes、shuffleWriteBytes；所有实验脚本
                统一调用
    ==========  =====================================================================

"Through the REST API or the event log" hides four traps that this module exists
to absorb, each found by measuring on the Standalone cluster and cross-checking
the two sources against each other rather than by reading the docs.

Counters are cumulative for the whole application
    So an experiment that runs nine configurations inside one ``SparkContext`` --
    which is what E3, E2-measured and every scale sweep do -- cannot read "the
    cost of configuration 4" out of one response.  It has to snapshot a baseline
    before the configuration and subtract afterwards.  :class:`StageRecorder` is
    that snapshot pair and is the only supported way to cost a slice of a run.
    The raw numbers stay application-wide; :func:`application_costs` exposes them
    for whole-run accounting.

``Remote Bytes Read`` is not shuffle read
    On a Standalone cluster whose executors fetch their own shuffle blocks from
    local disk, every byte read is *local*.  The E3 application (app id
    ``app-20261214124031-0023``) moved 804 MB of shuffle read through "local"
    and exactly **zero** bytes through "remote", so summing
    ``Remote Bytes Read`` alone records that run as costing nothing.  The REST
    aggregate ``shuffleReadBytes`` already includes both, and
    :func:`read_event_log_costs` therefore sums ``Remote Bytes Read`` +
    ``Local Bytes Read`` -- ``Remote Bytes Read To Disk`` is a subset of the
    former and must not be added again.

``executorCpuTime`` is meaningless for PySpark
    The JVM thread blocks on the Python worker while the worker burns the CPU, so
    the JVM's own CPU counters miss most of the work: one probe stage reported
    7,988 ms of ``executorRunTime`` and only 674 ms of ``executorCpuTime``.  Only
    :attr:`StageMetrics.executor_run_ms` is reported as a cost, because it covers
    the worker wall time the task thread waited on.

``/stages`` lists stages that never ran
    A stage Spark decides not to recompute because its input is cached still shows
    up in the REST list, carrying ``numTasks`` equal to the partition count and
    ``status == "SKIPPED"``; the event log never records it.  Summing ``numTasks``
    over the whole list therefore inflates the task count by every cached subtree:
    E3 reported 891 stage entries against 558 real ones and 9,135 tasks against
    5,463, while its shuffle totals matched the event log to the byte -- skipped
    stages move no data, so only the task count is affected.  ``from_stages``
    drops them and tallies them in :attr:`StageMetrics.skipped_stages`.

A collector never breaks an experiment
    Every failure mode -- UI disabled, UI port taken by another application, the
    application already gone, event log rotated away, malformed JSON -- degrades
    to blank cost columns and ``source = None``.  Losing measurements must not
    destroy a fifteen-minute run, and a blank column is the honest answer
    (handbook 16.5: 不适用的字段留空，不填 0).

The event-log fallback is opt-in on purpose: it can only ever report
application-wide totals, so inside a multi-configuration run it would attribute
somebody else's shuffle to the current configuration.  ``allow_app_wide=True``
is for scripts that run exactly one configuration per application (E4/E5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
import time

from common.config import load_config, load_spark_conf

__all__ = [
    "COST_FIELDS",
    "DETAIL_FIELDS",
    "MERGE_KEY",
    "SparkMetricsUnavailable",
    "StageMetrics",
    "StageRecorder",
    "UNIFIED_FIELDS",
    "application_costs",
    "collect_stage_metrics",
    "executor_count",
    "format_bytes",
    "read_event_log_costs",
    "stage_table",
    "write_unified_csv",
]


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------

#: Handbook 16.5 -- the one header every experiment CSV in ``results/`` carries.
#: It lives here because B-7 owns the contract; ``experiments/e03_end_to_end.py``
#: and ``tests/test_results_naming.py`` import it instead of keeping a copy that
#: can drift.
UNIFIED_FIELDS = [
    "exp", "tier", "algo", "feature", "b", "r", "m", "k_sig", "seed", "n_parts", "workers",
    "brute_map", "lsh_map", "map_loss", "recall_at_100", "cand_rate",
    "pred_recall", "pred_cand_rate", "stage_time_s", "shuffle_read_bytes",
    "shuffle_write_bytes", "notes",
]

#: The columns :meth:`StageRecorder.finish` always fills.  ``stage_time_s`` is
#: local wall clock, so it is available even when Spark's API is not.
COST_FIELDS = (
    "stage_time_s",
    "shuffle_read_bytes",
    "shuffle_write_bytes",
    "num_tasks",
    "executor_run_ms",
)

#: Extra counters that 16.5 has no column for.  They go to
#: ``results/spark_metrics_<exp>.json`` so E4/E5 can plot them.
DETAIL_FIELDS = (
    "num_complete_tasks",
    "num_failed_tasks",
    "stages",
    "skipped_stages",
    "memory_spilled_bytes",
    "disk_spilled_bytes",
)

#: Identity of one experiment row.  ``k_sig`` is derived from ``(b, r)`` and
#: ``seed`` is constant per run, so neither belongs in the key.
MERGE_KEY = ("exp", "tier", "algo", "feature", "b", "r", "m")

_NUMERIC_KEY_FIELDS = frozenset({"b", "r", "m"})


class SparkMetricsUnavailable(RuntimeError):
    """Spark's counters could not be read; the caller should record blanks."""


# ---------------------------------------------------------------------------
# A snapshot of the counters
# ---------------------------------------------------------------------------


def _to_int(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@dataclass(frozen=True)
class StageMetrics:
    """Application-wide totals, as Spark reports them.

    Every field is a cumulative counter, which is why subtracting two snapshots
    is meaningful and comparing one snapshot to an expected cost is not.
    """

    num_tasks: int = 0
    num_complete_tasks: int = 0
    num_failed_tasks: int = 0
    executor_run_ms: int = 0
    shuffle_read_bytes: int = 0
    shuffle_write_bytes: int = 0
    memory_spilled_bytes: int = 0
    disk_spilled_bytes: int = 0
    stages: int = 0
    skipped_stages: int = 0

    @classmethod
    def from_stages(cls, stages: Iterable[Mapping[str, Any]]) -> "StageMetrics":
        """Sum a ``/stages`` response into totals.

        Retried attempts are counted once each: a task that failed and ran again
        really did cost its shuffle twice, and hiding retries would understate
        exactly the cost the skew experiments are trying to expose.

        ``status == "SKIPPED"`` entries are excluded from the task count and
        tallied separately.  A skipped stage is a cached subtree Spark decided not
        to recompute: the REST list still carries it with ``numTasks`` equal to the
        partition count and ``numCompleteTasks == 0``, but no task ever started and
        the event log never records it at all.  Summing ``numTasks`` over the whole
        list therefore inflates the count by the size of every cached subtree --
        on E3 that was 891 stage entries against 558 real ones, and 9,135 tasks
        against 5,463.  Only the task count is affected: skipped stages move no
        bytes, so the shuffle totals match the event log exactly either way, which
        is why this stayed invisible until the two sources were compared directly.
        """
        totals = {field: 0 for field in cls.__dataclass_fields__}
        seen: set[tuple[Any, Any]] = set()
        for stage in stages:
            identity = (stage.get("stageId"), stage.get("attemptId"))
            if identity in seen:
                continue
            seen.add(identity)
            if str(stage.get("status") or "").upper() == "SKIPPED":
                totals["skipped_stages"] += 1
                continue
            totals["num_tasks"] += _to_int(stage.get("numTasks"))
            totals["num_complete_tasks"] += _to_int(stage.get("numCompleteTasks"))
            totals["num_failed_tasks"] += _to_int(stage.get("numFailedTasks"))
            totals["executor_run_ms"] += _to_int(stage.get("executorRunTime"))
            totals["shuffle_read_bytes"] += _to_int(stage.get("shuffleReadBytes"))
            totals["shuffle_write_bytes"] += _to_int(stage.get("shuffleWriteBytes"))
            totals["memory_spilled_bytes"] += _to_int(stage.get("memoryBytesSpilled"))
            totals["disk_spilled_bytes"] += _to_int(stage.get("diskBytesSpilled"))
            totals["stages"] += 1
        return cls(**totals)

    def __sub__(self, other: "StageMetrics") -> "StageMetrics":
        """Cost of a slice: the counters only ever grow, so subtract.

        A counter that went backwards means the response lost stage attempts
        (the UI keeps a bounded history).  Clamping at zero keeps the number
        honest-ish and never negative; ``shuffle_read_bytes`` turning into 0 is
        the signal that the baseline is no longer usable.
        """
        if not isinstance(other, StageMetrics):
            return NotImplemented
        return StageMetrics(**{
            field: max(getattr(self, field) - getattr(other, field), 0)
            for field in self.__dataclass_fields__
        })

    def as_dict(self) -> dict[str, int]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------

_DISCOVERY_TIMEOUT = 1.5       # per candidate port while hunting for the UI
_DEFAULT_PORTS = range(4040, 4050)


def _fetch_json(url: str, timeout: float) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _ui_base_candidates(sc=None, url: str | None = None) -> list[str]:
    """Where the driver's UI might be, most trustworthy first.

    ``sc.uiWebUrl`` is authoritative but can carry a hostname that only resolves
    on the cluster, so the loopback address on the same port and the default
    4040..4049 range are tried after it.
    """
    candidates: list[str] = []
    if url:
        candidates.append(url.rstrip("/"))
    port: str | None = None
    if sc is not None:
        reported = getattr(sc, "uiWebUrl", None)
        if reported:
            candidates.append(str(reported).rstrip("/"))
            marker = str(reported).rsplit(":", 1)[-1]
            if marker.isdigit():
                port = marker
        if port is None:
            try:
                configured = sc.getConf().get("spark.ui.port", None)
            except Exception:                      # pragma: no cover - py4j quirk
                configured = None
            if configured and str(configured) != "0":
                port = str(configured)
    if port:
        candidates.append(f"http://127.0.0.1:{port}")
    candidates.extend(f"http://127.0.0.1:{number}" for number in _DEFAULT_PORTS)

    unique: list[str] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    return unique


class StageRecorder:
    """Snapshot Spark's cumulative counters around one unit of work.

    Usage::

        recorder = StageRecorder(context)
        recorder.start()
        ...one configuration...
        cost = recorder.finish()        # dict, blanks when unavailable

    The object is reusable: calling :meth:`start` again re-baselines, so a loop
    over configurations can reuse one recorder.
    """

    def __init__(self, sc=None, *, url: str | None = None, app_id: str | None = None,
                 timeout: float = 10.0, event_log_dir: Path | str | None = None,
                 allow_app_wide: bool = False,
                 snapshot_attempts: int = 3, snapshot_delay: float = 0.3):
        self._sc = sc
        self._url = url.rstrip("/") if url else None
        self._app_id = app_id
        self._timeout = timeout
        self._event_log_dir = event_log_dir
        self._allow_app_wide = allow_app_wide
        self._snapshot_attempts = max(1, int(snapshot_attempts))
        self._snapshot_delay = float(snapshot_delay)
        self._resolved_base: str | None = None
        self._baseline: StageMetrics | None = None
        self._started_at: float | None = None
        self._last_source: str | None = None
        self._notes: list[str] = []

    # -- identity ---------------------------------------------------------
    @property
    def app_id(self) -> str | None:
        if self._app_id:
            return self._app_id
        if self._sc is not None:
            try:
                self._app_id = self._sc.applicationId
            except Exception:                      # pragma: no cover - py4j quirk
                self._app_id = None
        return self._app_id

    def _configured_event_log(self) -> Path | None:
        if self._event_log_dir is not None:
            text = str(self._event_log_dir)
        elif self._sc is not None:
            try:
                text = self._sc.getConf().get("spark.eventLog.dir", "") or ""
            except Exception:                      # pragma: no cover - py4j quirk
                text = ""
        else:
            text = ""
        if not text:
            return None
        for prefix in ("file://", "file:"):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break
        return Path(text)

    # -- REST -------------------------------------------------------------
    def _base(self) -> str:
        """First UI base that knows about this application (cached)."""
        if self._resolved_base is not None:
            return self._resolved_base
        app_id = self.app_id
        if not app_id:
            raise SparkMetricsUnavailable("no application id (is a SparkContext live?)")
        errors: list[str] = []
        for candidate in _ui_base_candidates(self._sc, self._url):
            try:
                applications = _fetch_json(f"{candidate}/api/v1/applications",
                                           _DISCOVERY_TIMEOUT)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                errors.append(f"{candidate}: {exc}")
                continue
            known = {str(entry.get("id")) for entry in applications or []}
            if app_id in known:
                self._resolved_base = candidate
                return candidate
            errors.append(f"{candidate}: 应用列表里没有 {app_id}")
        raise SparkMetricsUnavailable("; ".join(errors[-3:]) or "找不到 Spark UI")

    def _get(self, path: str) -> Any:
        """GET a REST path, converting transport failures into our own error.

        A collector may never terminate the experiment it is measuring, so a
        connection reset halfway through a sweep has to arrive as a value the
        caller already handles, not as ``URLError`` escaping from ``finish``.
        """
        try:
            return _fetch_json(f"{self._base()}{path}", self._timeout)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self._resolved_base = None            # re-discover on the next attempt
            raise SparkMetricsUnavailable(f"{path}: {exc}") from exc

    def snapshot(self) -> StageMetrics:
        """Current application-wide totals."""
        stages = self._get(f"/api/v1/applications/{self.app_id}/stages")
        return StageMetrics.from_stages(stages or [])

    def _snapshot(self) -> StageMetrics:
        """``snapshot()`` with a short retry.

        Right after a fresh SparkContext the UI answers ``/applications`` before it
        serves ``/applications/<id>/stages``, so the very first baseline of an
        experiment can fail while every later one works.  That race cost E10 the
        cost columns of its first point (``cost_source=None``), which is a hole in a
        CSV that nobody would notice later.  Three quick attempts turn the race
        into a measurement; a genuinely unreachable UI still fails after them.
        """
        last: SparkMetricsUnavailable | None = None
        for attempt in range(self._snapshot_attempts):
            try:
                return self.snapshot()
            except SparkMetricsUnavailable as exc:
                last = exc
                if attempt + 1 < self._snapshot_attempts:
                    time.sleep(self._snapshot_delay)
        raise last if last is not None else SparkMetricsUnavailable("snapshot failed")

    def available(self) -> bool:
        try:
            self._base()
            return True
        except SparkMetricsUnavailable:
            return False

    # -- measurement ------------------------------------------------------
    def start(self) -> StageMetrics | None:
        """Record the baseline for the unit of work about to run."""
        self._started_at = time.monotonic()
        self._baseline = None
        self._notes = []
        try:
            self._baseline = self._snapshot()
            self._last_source = "rest"
        except SparkMetricsUnavailable as exc:
            self._last_source = None
            self._notes.append(f"REST 不可用: {exc}")
        return self._baseline

    def finish(self) -> dict[str, Any]:
        """Return the cost of the slice, blanks where nothing could be read."""
        elapsed = None
        if self._started_at is not None:
            elapsed = time.monotonic() - self._started_at

        cost: dict[str, Any] = {field: None for field in COST_FIELDS}
        cost["stage_time_s"] = round(elapsed, 1) if elapsed is not None else None
        cost["source"] = None
        cost["app_id"] = self.app_id
        cost["app_wide"] = False
        cost["notes"] = []                         # filled at the very end: every
                                                   # branch below may add a note

        measured = self._delta_from_rest()
        if measured is not None:
            self._fill(cost, measured)
            cost["source"] = "rest"
        elif self._allow_app_wide:
            measured = self._whole_app_from_event_log()
            if measured is not None:
                self._fill(cost, measured)
                cost["source"] = "eventlog"
                cost["app_wide"] = True
                self._notes.append("eventLog 只能给应用级总量，无法归属到单个配置")

        cost["notes"] = list(self._notes)
        self._started_at = None
        self._baseline = None
        return cost

    def _delta_from_rest(self) -> StageMetrics | None:
        if self._baseline is None:
            return None
        try:
            return self._snapshot() - self._baseline
        except SparkMetricsUnavailable as exc:
            self._notes.append(f"REST 结束快照失败: {exc}")
            return None

    def _whole_app_from_event_log(self) -> StageMetrics | None:
        directory = self._configured_event_log()
        if directory is None or not self.app_id:
            return None
        try:
            return read_event_log_costs(self.app_id, directory)
        except (OSError, ValueError) as exc:
            self._notes.append(f"eventLog 读取失败: {exc}")
            return None

    @staticmethod
    def _fill(cost: dict[str, Any], measured: StageMetrics) -> None:
        for field in COST_FIELDS:
            if field == "stage_time_s":
                continue
            cost[field] = getattr(measured, field)
        for field in DETAIL_FIELDS:
            cost[field] = getattr(measured, field)

    # -- context manager convenience --------------------------------------
    def __enter__(self) -> "StageRecorder":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        if self._started_at is not None:
            self.finish()

    def __repr__(self) -> str:                      # pragma: no cover - debugging
        return f"StageRecorder(app_id={self.app_id!r}, base={self._resolved_base!r})"


def application_costs(sc=None, *, url: str | None = None, app_id: str | None = None,
                      timeout: float = 10.0) -> StageMetrics:
    """Application-wide totals with no subtraction, for whole-run accounting."""
    return StageRecorder(sc, url=url, app_id=app_id, timeout=timeout).snapshot()


def stage_table(sc=None, *, url: str | None = None, app_id: str | None = None,
                timeout: float = 10.0) -> list[dict[str, Any]]:
    """Per-stage rows straight from the REST API, for the CLI and for E4."""
    recorder = StageRecorder(sc, url=url, app_id=app_id, timeout=timeout)
    stages = recorder._get(f"/api/v1/applications/{recorder.app_id}/stages") or []
    rows = []
    for stage in stages:
        rows.append({
            "stage_id": stage.get("stageId"),
            "attempt_id": stage.get("attemptId"),
            "name": stage.get("name"),
            "status": stage.get("status"),
            "num_tasks": _to_int(stage.get("numTasks")),
            "executor_run_ms": _to_int(stage.get("executorRunTime")),
            "shuffle_read_bytes": _to_int(stage.get("shuffleReadBytes")),
            "shuffle_write_bytes": _to_int(stage.get("shuffleWriteBytes")),
            "spill_bytes": _to_int(stage.get("memoryBytesSpilled"))
                           + _to_int(stage.get("diskBytesSpilled")),
        })
    return rows


def executor_count(sc=None, *, url: str | None = None, app_id: str | None = None,
                   timeout: float = 10.0) -> int:
    """How many executors the application actually got, driver excluded.

    E5 asks Spark for one or two workers by capping ``spark.cores.max``; this is
    how the experiment confirms it got what it asked for instead of assuming it.
    """
    recorder = StageRecorder(sc, url=url, app_id=app_id, timeout=timeout)
    executors = recorder._get(f"/api/v1/applications/{recorder.app_id}/executors") or []
    return len([entry for entry in executors if str(entry.get("id")) != "driver"])


# ---------------------------------------------------------------------------
# event log (the post-mortem path)
# ---------------------------------------------------------------------------
def _event_log_file(app_id: str, directory: Path) -> Path | None:
    candidate = Path(directory) / app_id
    if candidate.is_file():
        return candidate
    rolled = sorted(Path(directory).glob(f"{app_id}*"))
    return rolled[0] if rolled else None


def read_event_log_costs(app_id: str, directory: Path | str) -> StageMetrics | None:
    """Reconstruct application-wide totals from a Spark event log.

    Spark 3.5 logs one ``SparkListenerTaskEnd`` per task, each carrying full task
    metrics -- the E3 log is 13,160 events for 5,463 tasks -- so the totals come
    out of the task ends, not the stage-completed events (which carry no shuffle
    byte counters).

    Shuffle read is ``Remote Bytes Read + Local Bytes Read``: see the module
    docstring for why the remote half alone is not the number.
    """
    path = _event_log_file(app_id, Path(directory))
    if path is None:
        raise FileNotFoundError(f"{Path(directory)} 下没有 {app_id} 的 eventLog")

    totals = {field: 0 for field in StageMetrics.__dataclass_fields__}
    stages: set[int] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("Event")
            if kind == "SparkListenerStageCompleted":
                stage = (event.get("Stage Info") or {}).get("Stage ID")
                if stage is not None:
                    stages.add(int(stage))
            elif kind == "SparkListenerTaskEnd":
                metrics = event.get("Task Metrics") or {}
                read = metrics.get("Shuffle Read Metrics") or {}
                write = metrics.get("Shuffle Write Metrics") or {}
                totals["num_tasks"] += 1
                if (event.get("Task End Reason") or {}).get("Reason") == "Success":
                    totals["num_complete_tasks"] += 1
                else:
                    totals["num_failed_tasks"] += 1
                totals["executor_run_ms"] += _to_int(metrics.get("Executor Run Time"))
                totals["shuffle_read_bytes"] += (
                    _to_int(read.get("Remote Bytes Read")) + _to_int(read.get("Local Bytes Read"))
                )
                totals["shuffle_write_bytes"] += _to_int(write.get("Shuffle Bytes Written"))
                totals["memory_spilled_bytes"] += _to_int(metrics.get("Memory Bytes Spilled"))
                totals["disk_spilled_bytes"] += _to_int(metrics.get("Disk Bytes Spilled"))
    totals["stages"] = len(stages)
    # ``skipped_stages`` stays 0: the event log never records a stage Spark chose
    # not to recompute, which is precisely why the task count here is the honest
    # one and the REST list needs the filter in ``StageMetrics.from_stages``.
    return StageMetrics(**totals)


# ---------------------------------------------------------------------------
# Writing the contract CSV
# ---------------------------------------------------------------------------


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def merge_key(row: Mapping[str, Any], fields: Iterable[str] = MERGE_KEY) -> tuple[str, ...]:
    """Identity of a row for the merge, normalised to strings.

    A row read back from the CSV holds ``"128"`` while a freshly computed row
    holds ``128``; comparing them directly would silently keep both copies of the
    same configuration.  Every field is therefore stringified, numeric fields are
    canonicalised through ``int``, and ``tier`` is upper-cased.
    """
    key: list[str] = []
    for field in fields:
        value = row.get(field, "")
        text = "" if value is None else str(value).strip()
        if field in _NUMERIC_KEY_FIELDS and text:
            try:
                text = str(int(float(text)))
            except (TypeError, ValueError):
                pass
        elif field == "tier":
            text = text.upper()
        key.append(text)
    return tuple(key)


def write_unified_csv(path: Path | str, rows: Sequence[Mapping[str, Any]], *,
                      key: Iterable[str] = MERGE_KEY,
                      fieldnames: Sequence[str] = UNIFIED_FIELDS) -> int:
    """Merge ``rows`` into the 16.5 CSV, replacing rows with the same key.

    ``lineterminator="\\n"`` is deliberate: the CSV files are tracked in git and
    the default ``\\r\\n`` turns every rerun into a whole-file diff.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key_fields = tuple(key)
    fresh = {merge_key(row, key_fields) for row in rows}

    def canonical(row: Mapping[str, Any]) -> dict[str, Any]:
        """Write the key fields in their normalised form.

        Matching normalises ``tier`` and ``b``/``r``/``m``, but writing the raw
        values would still leave ``s`` and ``S`` in the file as two rows that only
        happen to merge -- readable as duplicates, and a diff on every rerun.
        """
        entry = {field: row.get(field) for field in fieldnames}
        for field, value in zip(key_fields, merge_key(row, key_fields)):
            entry[field] = value
        return entry

    kept: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if merge_key(row, key_fields) not in fresh:
                    kept.append(row)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames),
                                extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in kept + [canonical(row) for row in rows]:
            writer.writerow({field: ("" if _is_blank(row.get(field)) else row.get(field))
                             for field in fieldnames})
    return len(kept) + len(rows)


def _write_sidecar(path: Path, exp_name: str, row: Mapping[str, Any],
                   cost: Mapping[str, Any], key: Iterable[str] = MERGE_KEY) -> None:
    """Keep the counters that 16.5 has no column for, keyed like the CSV."""
    records: list[dict[str, Any]] = []
    if path.is_file():
        try:
            records = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            records = []
        if not isinstance(records, list):
            records = []

    identity = merge_key(row, key)
    records = [entry for entry in records if tuple(entry.get("key") or ()) != identity]
    records.append({
        "key": list(identity),
        "exp": exp_name,
        "source": cost.get("source"),
        "app_id": cost.get("app_id"),
        "app_wide": bool(cost.get("app_wide")),
        "cost": {field: cost.get(field) for field in COST_FIELDS + DETAIL_FIELDS},
        "notes": cost.get("notes") or [],
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")


def collect_stage_metrics(exp_name: str, params: Mapping[str, Any], *,
                          cost: Mapping[str, Any] | None = None,
                          results_dir: Path | str | None = None,
                          key: Iterable[str] = MERGE_KEY,
                          fieldnames: Sequence[str] = UNIFIED_FIELDS) -> dict[str, Any]:
    """Append one experiment row to ``results/metrics_<exp>.csv`` (handbook 16.5).

    ``params`` carries whatever the experiment knows.  ``cost`` -- normally a
    :meth:`StageRecorder.finish` result -- fills the cost columns **only where
    ``params`` left them blank**, so an experiment that measured its own wall
    clock keeps ownership of ``stage_time_s`` while the shuffle bytes come from
    Spark.

    Returns ``{"path", "sidecar", "rows", "row", "cost"}``.
    """
    root = Path(results_dir) if results_dir is not None else load_config().results_root
    cost = dict(cost or {})

    row: dict[str, Any] = {field: params.get(field) for field in fieldnames}
    row["exp"] = exp_name
    for field in COST_FIELDS:
        if field in fieldnames and _is_blank(row.get(field)) and not _is_blank(cost.get(field)):
            row[field] = cost[field]

    csv_path = root / f"metrics_{exp_name}.csv"
    total = write_unified_csv(csv_path, [row], key=key, fieldnames=fieldnames)

    sidecar = root / f"spark_metrics_{exp_name}.json"
    try:
        _write_sidecar(sidecar, exp_name, row, cost, key)
    except OSError:                                # pragma: no cover - disk full etc.
        sidecar = None

    return {"path": csv_path, "sidecar": sidecar, "rows": total, "row": row, "cost": cost}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def format_bytes(value: Any) -> str:
    if value is None:
        return "-"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(size) < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"                        # pragma: no cover - unreachable


def _print_metrics(label: str, metrics: StageMetrics) -> None:
    print(f"  {label}")
    print(f"    tasks            : {metrics.num_tasks} "
          f"(完成 {metrics.num_complete_tasks} / 失败 {metrics.num_failed_tasks})")
    print(f"    executor run     : {metrics.executor_run_ms / 1000.0:.1f} s")
    print(f"    shuffle write    : {format_bytes(metrics.shuffle_write_bytes)}")
    print(f"    shuffle read     : {format_bytes(metrics.shuffle_read_bytes)}")
    print(f"    spill            : {format_bytes(metrics.memory_spilled_bytes + metrics.disk_spilled_bytes)}")
    print(f"    stages           : {metrics.stages}"
          + (f"（另有 {metrics.skipped_stages} 个跳过，未计入任务数）"
             if metrics.skipped_stages else ""))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="读取 Spark 的资源计量（B-7）：REST API 优先，eventLog 兜底")
    parser.add_argument("--app-id", default=None, help="应用 id；默认取活动 SparkContext")
    parser.add_argument("--url", default=None, help="Spark UI 地址，如 http://127.0.0.1:4040")
    parser.add_argument("--event-log-dir", default=None,
                        help="eventLog 目录，默认读 conf/spark.yaml")
    parser.add_argument("--list", action="store_true", help="列出 eventLog 里的应用")
    parser.add_argument("--stages", action="store_true", help="打印逐 stage 明细（仅 REST）")
    parser.add_argument("--sidecar", default=None, help="打印 spark_metrics_<exp>.json")
    args = parser.parse_args(argv)

    if args.sidecar:
        path = Path(args.sidecar)
        if not path.is_file():
            print(f"没有这个文件: {path}", file=sys.stderr)
            return 1
        for entry in json.loads(path.read_text(encoding="utf-8")):
            key = "/".join(entry.get("key") or [])
            cost = entry.get("cost") or {}
            print(f"=== {key}  来源={entry.get('source')}  应用={entry.get('app_id')}")
            print(f"    stage_time_s      : {cost.get('stage_time_s')}")
            print(f"    shuffle write     : {format_bytes(cost.get('shuffle_write_bytes'))}")
            print(f"    shuffle read      : {format_bytes(cost.get('shuffle_read_bytes'))}")
            print(f"    tasks / run ms    : {cost.get('num_tasks')} / {cost.get('executor_run_ms')}")
            for note in entry.get("notes") or []:
                print(f"    注意: {note}")
        return 0

    directory = args.event_log_dir
    if directory is None:
        directory = str(load_spark_conf().get("event_log_dir", "file:///tmp/spark-events"))
    directory = str(directory).replace("file://", "", 1).replace("file:", "", 1)

    if args.list:
        found = sorted(Path(directory).glob("app-*"))
        if not found:
            print(f"{directory} 下没有 eventLog")
            return 1
        for path in found:
            print(f"{path.name}  {path.stat().st_size / 1024:9.1f} KB")
        return 0

    if args.app_id and (args.stages or args.url):
        try:
            print(f"应用 {args.app_id} 逐 stage 明细:")
            for row in stage_table(url=args.url, app_id=args.app_id):
                print(f"  stage {row['stage_id']}.{row['attempt_id']} {row['status']:<9} "
                      f"tasks={row['num_tasks']:<4} run={row['executor_run_ms']} ms "
                      f"写={format_bytes(row['shuffle_write_bytes'])} "
                      f"读={format_bytes(row['shuffle_read_bytes'])}  {row['name']}")
            return 0
        except SparkMetricsUnavailable as exc:
            print(f"REST 不可用（{exc}），改用 eventLog", file=sys.stderr)

    app_id = args.app_id
    if app_id:
        try:
            _print_metrics(f"{app_id}（eventLog）", read_event_log_costs(app_id, directory))
            return 0
        except (FileNotFoundError, OSError) as exc:
            print(f"eventLog 读取失败: {exc}", file=sys.stderr)
            return 1

    try:
        recorder = StageRecorder(url=args.url)
        _print_metrics(f"{recorder.app_id}（REST 总量）", recorder.snapshot())
        return 0
    except SparkMetricsUnavailable as exc:
        print(f"没有可读的 Spark 计量: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":                         # pragma: no cover - CLI
    raise SystemExit(main())
