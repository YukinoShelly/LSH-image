"""Common infrastructure shared by the Spark pipeline, the experiments and the demo.

Handbook v3.0 section 11 assigns this package to member B:

* ``config``        - reads ``conf/config.yaml`` and derives every random seed
* ``spark_session`` - one place that builds the SparkSession/Context, switches
                      between ``local[*]`` and ``spark://``, and ships this
                      repository to the executors

``spark_session`` is imported lazily so that reading the configuration (which the
unit tests and the demo do) never drags PySpark into the process.
"""

from .config import Config, derive_seed, expand_path, load_config, load_spark_conf

__all__ = [
    "Config",
    "create_context",
    "create_session",
    "derive_seed",
    "expand_path",
    "load_config",
    "load_spark_conf",
    "ship_project",
]

_LAZY = {"create_context", "create_session", "ship_project"}


def __getattr__(name: str):
    if name in _LAZY:
        from . import spark_session

        return getattr(spark_session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
