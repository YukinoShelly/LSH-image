"""One place that builds Spark and ships this repository to the executors (B-1).

Why this module exists -- three things cost real time on this machine and are
easy to get wrong silently:

1. **Executors do not run the virtualenv interpreter.** For Standalone executors
   this Spark build ignores both ``spark.pyspark.python`` and
   ``spark.executorEnv.PYSPARK_PYTHON`` and always starts ``/usr/bin/python3``;
   only the *driver's* ``PYSPARK_PYTHON`` environment variable changes what a
   ``local[*]`` job uses. :func:`create_context` therefore sets the environment
   variables and :func:`self_check` reports which interpreter the executors see,
   so the mismatch is visible rather than mysterious. Standalone executors
   additionally need the runtime dependencies in the system interpreter
   (``python3 -m pip install --user numpy pyarrow``); that is documented in
   ``docs/环境与集群部署.md``.
2. **Executors have no repository on ``sys.path``.** A function pickled *by
   reference* fails with a bare ``ModuleNotFoundError`` hidden inside a Java
   stack trace. :func:`ship_project` zips the packages and calls ``addPyFile``.
3. **``PYTHONHASHSEED`` must be fixed** (appendix B, item 1), otherwise string
   hashing changes the bucket layout between runs and "re-run gives the same
   numbers" stops being true.

Everything is driven by ``conf/spark.yaml``; pass ``local=True`` (or
``master="local[8]"``) to run the identical job without the cluster.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from common.config import PROJECT_ROOT, load_config, load_spark_conf

__all__ = [
    "build_spark_conf",
    "create_context",
    "create_session",
    "executor_interpreter",
    "self_check",
    "ship_project",
]

DEFAULT_PACKAGES = ("lsh", "features", "eval", "data_prep", "common", "pipeline")


def build_spark_conf(spark_conf: dict, master: str | None = None,
                     local: bool = False, overrides: dict | None = None):
    """Turn ``conf/spark.yaml`` into a ``SparkConf``."""
    from pyspark import SparkConf

    settings = dict(spark_conf)
    chosen_master = master or (settings.get("local_master") if local else settings.get("master"))
    if not chosen_master:
        raise SystemExit("conf/spark.yaml 里没有可用的 master")

    conf = SparkConf().setMaster(chosen_master).setAppName(settings.get("app_name", "lsh-image"))
    for key, target in (
        ("driver_memory", "spark.driver.memory"),
        ("executor_memory", "spark.executor.memory"),
        ("executor_cores", "spark.executor.cores"),
        ("cores_max", "spark.cores.max"),
        ("serializer", "spark.serializer"),
        ("shuffle_partitions", "spark.sql.shuffle.partitions"),
    ):
        if settings.get(key) is not None:
            conf.set(target, str(settings[key]))

    conf.set("spark.python.worker.reuse", "true")
    conf.set("spark.executorEnv.PYTHONHASHSEED", str(settings.get("python_hash_seed", 0)))
    conf.set("spark.pyspark.driver.python", sys.executable)

    if settings.get("event_log"):
        conf.set("spark.eventLog.enabled", "true")
        event_log_dir = str(settings.get("event_log_dir", "file:///tmp/spark-events"))
        # Spark refuses to start if the event-log directory is missing, and /tmp is
        # wiped by every reboot on this VM -- create it instead of failing.
        if event_log_dir.startswith("file:"):
            Path(event_log_dir.replace("file://", "", 1).replace("file:", "", 1)).mkdir(
                parents=True, exist_ok=True
            )
        conf.set("spark.eventLog.dir", event_log_dir)
    conf.set("spark.ui.enabled", "true" if settings.get("ui", True) else "false")

    for key, value in (overrides or {}).items():
        conf.set(str(key), str(value))
    return conf


def executor_interpreter() -> str:
    """The python the executors will use for a ``local[*]`` job.

    Exporting it is the only reliable switch; see the module docstring.
    """
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    return os.environ["PYSPARK_PYTHON"]


def ship_project(sc, packages=DEFAULT_PACKAGES) -> str:
    """Zip the project packages and register them with ``addPyFile``."""
    missing = [name for name in packages if not (PROJECT_ROOT / name).is_dir()]
    if missing:
        raise ValueError(f"unknown packages to ship: {missing}")
    archive = Path(tempfile.gettempdir()) / "lsh_image_project.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in packages:
            for path in sorted((PROJECT_ROOT / name).rglob("*.py")):
                bundle.write(path, arcname=str(path.relative_to(PROJECT_ROOT)))
    sc.addPyFile(str(archive))
    return archive.name


def create_session(config=None, spark_conf: dict | None = None, master: str | None = None,
                   local: bool = False, ship: bool = True, overrides: dict | None = None):
    """Create (or fetch) a ``SparkSession`` from the project configuration."""
    from pyspark.sql import SparkSession

    executor_interpreter()
    config = config or load_config()
    spark_conf = spark_conf if spark_conf is not None else load_spark_conf()
    conf = build_spark_conf(spark_conf, master=master, local=local, overrides=overrides)
    session = SparkSession.builder.config(conf=conf).getOrCreate()
    if ship:
        ship_project(session.sparkContext)
    return session


def create_context(config=None, spark_conf: dict | None = None, master: str | None = None,
                   local: bool = False, ship: bool = True, overrides: dict | None = None,
                   app_name: str | None = None):
    """Create a ``SparkContext`` for RDD work (the pipeline's usual entry point)."""
    from pyspark import SparkContext

    executor_interpreter()
    spark_conf = spark_conf if spark_conf is not None else load_spark_conf()
    conf = build_spark_conf(spark_conf, master=master, local=local, overrides=overrides)
    if app_name:
        conf.setAppName(app_name)
    context = SparkContext(conf=conf)
    context.setLogLevel("ERROR")
    if ship:
        ship_project(context)
    return context


def _java_version() -> str:
    try:
        output = subprocess.run(
            ["java", "-version"], capture_output=True, text=True, timeout=20
        )
        first = (output.stderr or output.stdout).splitlines()[0]
        return first.strip()
    except Exception as exc:                      # pragma: no cover - env dependent
        return f"unavailable ({exc})"


def _master_workers(spark_conf: dict) -> dict:
    """Read the Standalone master UI for the alive worker count (B-1 acceptance)."""
    import urllib.request

    master = str(spark_conf.get("master", ""))
    if not master.startswith("spark://"):
        return {"available": False, "reason": "master is not spark://"}
    host = master.split("//", 1)[1].split(":")[0]
    port = 8080
    raw = str(spark_conf.get("master_webui_port", port))
    url = f"http://{host}:{raw}/json/"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        return {"available": False, "reason": f"{url} 不可达: {exc}"}
    return {
        "available": True,
        "url": url,
        "status": payload.get("status"),
        "alive_workers": payload.get("aliveworkers"),
        "cores": payload.get("cores"),
        "memory_mb": payload.get("memory"),
    }


def self_check(config=None, spark_conf: dict | None = None) -> dict:
    """Environment check required by B-1: versions, interpreter, workers."""
    import pyspark

    config = config or load_config()
    spark_conf = spark_conf if spark_conf is not None else load_spark_conf()
    try:
        import numpy
        numpy_version = numpy.__version__
    except ImportError:                           # pragma: no cover
        numpy_version = "MISSING"
    try:
        import pyarrow
        pyarrow_version = pyarrow.__version__
    except ImportError:                           # pragma: no cover
        pyarrow_version = "MISSING"

    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "executor_python": executor_interpreter(),
        "pyspark": pyspark.__version__,
        "java": _java_version(),
        "numpy": numpy_version,
        "pyarrow": pyarrow_version,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", spark_conf.get("python_hash_seed")),
        "master": spark_conf.get("master"),
        "local_master": spark_conf.get("local_master"),
        "tier": config.tier,
        "datasets": config.datasets(),
        "partitions": config.index.get("partitions"),
        "workers": _master_workers(spark_conf),
    }


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="环境自检（契约 B-1 验收）")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--spark-config", type=Path, default=None)
    args = parser.parse_args(argv)

    report = self_check(
        load_config(args.config) if args.config else None,
        load_spark_conf(args.spark_config) if args.spark_config else None,
    )
    print("=== 环境自检 ===")
    for key in ("python", "python_executable", "executor_python", "pyspark", "java",
                "numpy", "pyarrow", "python_hash_seed", "master", "tier", "datasets",
                "partitions"):
        print(f"  {key:<20} {report[key]}")
    workers = report["workers"]
    if workers.get("available"):
        print(f"  {'workers':<20} master={workers['status']} "
              f"alive={workers['alive_workers']} cores={workers['cores']} "
              f"mem={workers['memory_mb']}MB")
    else:
        print(f"  {'workers':<20} 未检查（{workers.get('reason')}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
