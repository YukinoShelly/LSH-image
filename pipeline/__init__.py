"""Distributed pipeline: the RDD operator chains of handbook v3.0 section 8.

Member B owns this package. The layout follows section 11:

==================  ==========================================================
``build_index``      B-3  SimHash/MinHash/MIH signatures -> banding -> partitionBy
``query_batch``      B-4  probe -> co-partitioned join -> distinct -> rerank
``near_dup``         B-5  self-join inside buckets, truncation / subdivision
``connected_components``  B-6  iterative join + reduceByKey(min)
==================  ==========================================================

Rules that apply to every module here:

* call ``lsh/`` for the algorithms -- never copy an implementation into the
  pipeline (handbook §11);
* get the SparkContext from :func:`common.create_context`, which also ships this
  repository to the executors and pins ``PYTHONHASHSEED``;
* read every parameter (bands, rows, partitions, bucket cap) from ``Config`` so
  that ``conf/config.yaml`` stays the single source of truth.
"""

__all__: list[str] = []
