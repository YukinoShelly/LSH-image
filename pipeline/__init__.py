"""Distributed pipeline: RDD operator chains for the LSH stages.

Handbook section 10 keeps the Spark stages here -- ``build_index``,
``query_batch``, ``near_dup`` and ``connected_components`` -- while the pure
algorithm stays in ``lsh/`` and the single-process reference in ``features/`` and
``eval/``.

``spark_runtime`` holds the two things every job needs: a context factory and
the ``addPyFile`` shim that makes the project importable on executors.
"""

from .spark_runtime import make_context, ship_project

__all__ = ["make_context", "ship_project"]
