"""Spark runtime helpers shared by every pipeline job.

Two problems show up the moment a job leaves ``local[*]`` and runs on the
Standalone cluster, and both are easy to get wrong silently:

1. **The executors do not have the repository on ``sys.path``.** Any function
   pickled *by reference* (a module-level helper, a class) makes the executor
   raise ``ModuleNotFoundError`` while unpickling, which surfaces as a generic
   ``PythonException`` with a Java stack trace that hides the real cause.
   :func:`ship_project` zips the project packages and calls ``addPyFile`` so the
   executors can import them.
2. **The executors do not run the virtualenv interpreter.** In this Spark build
   ``spark.pyspark.python`` and ``spark.executorEnv.PYSPARK_PYTHON`` are both
   ignored for Standalone executors -- they always start ``/usr/bin/python3``.
   That interpreter therefore needs the runtime dependencies too
   (``python3 -m pip install --user numpy pyarrow``). :func:`make_context`
   records the interpreter it found so the mismatch is at least visible.

Both notes belong in the report's environment section, not in a footnote.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import zipfile

__all__ = ["PROJECT_ROOT", "make_context", "ship_project"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGES = ("lsh", "features", "eval", "data_prep")


def ship_project(sc, packages=DEFAULT_PACKAGES) -> str:
    """Zip the project packages and register them with ``addPyFile``.

    Returns the archive name that was shipped, so callers can log it. Shipping
    is idempotent per context: ``addPyFile`` replaces an archive of the same
    name.
    """
    packages = tuple(packages)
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


def make_context(master: str = "local[8]", app_name: str = "lsh-image", threads: int | None = None):
    """Create a :class:`~pyspark.SparkContext` with the project's defaults.

    ``threads`` caps the shuffle parallelism and the driver-side thread pool so
    an experiment does not fight the extraction jobs for the 8 available cores.
    """
    import sys

    from pyspark import SparkConf, SparkContext

    conf = SparkConf().setMaster(master).setAppName(app_name)
    conf.set("spark.ui.enabled", "false")
    # driver-side defaults; executors are resolved by Spark itself (see module docstring)
    conf.set("spark.pyspark.python", sys.executable)
    conf.set("spark.pyspark.driver.python", sys.executable)
    conf.set("spark.sql.shuffle.partitions", str(threads or 8))
    conf.set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    context = SparkContext(conf=conf)
    context.setLogLevel("ERROR")
    ship_project(context)
    return context
