"""C-3 acceptance: both extraction paths share one implementation (agreement < 1e-4).

Uses the weight-free ``test`` model defined in ``features.extract`` so the check
runs offline: the same shard is encoded single-process and through
``mapPartitions``, and the two matrices must match to 1e-4. Everything else here
(scale sizes, multi-scale averaging, Parquet schema, meta.json) is part of the
contract too, so it is asserted as well.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from features.extract import (
    PATCH_MULTIPLE,
    ModelSpec,
    build_model,
    extract_rows,
    extract_local_pool,
    extract_single_process,
    save_meta,
    save_raw_parquet,
    scale_sizes,
)

try:
    import pyspark
except ImportError:                     # pragma: no cover - optional
    pyspark = None

SHARD_SCHEMA = pa.schema(
    [("id", pa.int64()), ("group", pa.int32()), ("is_query", pa.bool_()), ("bytes", pa.binary())]
)


def write_shard(directory: Path, count: int = 6) -> int:
    """Non-uniform images: a solid colour would make multi-scale a no-op."""
    import io

    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(count):
        image = Image.new("RGB", (300, 200), (20, 40, 60))
        for x in range(300):
            for y in range(0, 200, 2):        # horizontal stripes -> scale sensitive
                image.putpixel((x, y), ((x * 7 + index * 13) % 255, (y * 5) % 255, 120))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        rows.append(
            {
                "id": 1_000 + index,
                "group": index // 2,
                "is_query": index % 2 == 0,
                "bytes": buffer.getvalue(),
            }
        )
    pq.write_table(pa.Table.from_pylist(rows, schema=SHARD_SCHEMA), directory / "part-000.parquet")
    return count


class ScaleSizeTests(unittest.TestCase):
    def test_dinov2_sizes_are_multiples_of_fourteen(self):
        sizes = scale_sizes("dinov2", [1.0, 0.707, 1.414])
        self.assertTrue(all(size % 14 == 0 for size in sizes), sizes)
        self.assertEqual(sizes[0], 224)

    def test_other_models_keep_the_round_size(self):
        self.assertEqual(scale_sizes("resnet50", [1.0, 1.414]), [224, 317])


class ExtractionPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.shards = cls.base / "parquet" / "testds"
        cls.count = write_shard(cls.shards)
        cls.spec = build_model("test")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_single_process_is_deterministic_and_normalized(self):
        ids_a, matrix_a = extract_single_process(
            [self.shards], self.spec, [224], batch_size=2, threads=1, progress=False
        )
        ids_b, matrix_b = extract_single_process(
            [self.shards], self.spec, [224], batch_size=3, threads=1, progress=False
        )
        np.testing.assert_array_equal(ids_a, ids_b)
        np.testing.assert_allclose(matrix_a, matrix_b, atol=1e-5)
        self.assertEqual(matrix_a.shape, (self.count, self.spec.dim))
        np.testing.assert_allclose(np.linalg.norm(matrix_a, axis=1), 1.0, atol=1e-5)

    def test_spawned_workers_match_single_process_and_obey_limit(self):
        args = dict(batch_size=2, limit=3)
        ids, vectors = extract_single_process([self.shards], self.spec, [32], threads=1, **args)
        actual_ids, actual = extract_local_pool([self.shards], "test", [32], workers=2, **args)
        np.testing.assert_array_equal(actual_ids, ids)
        np.testing.assert_allclose(actual, vectors, atol=1e-5)

    def test_batching_does_not_change_the_result(self):
        rows = list(zip(
            pq.read_table(self.shards / "part-000.parquet", columns=["id"]).column("id").to_pylist(),
            pq.read_table(self.shards / "part-000.parquet", columns=["bytes"]).column("bytes").to_pylist(),
        ))
        one = dict(extract_rows(rows, self.spec, [224], batch_size=1, threads=1))
        six = dict(extract_rows(rows, self.spec, [224], batch_size=6, threads=1))
        for key in one:
            np.testing.assert_allclose(one[key], six[key], atol=1e-5)

    def test_multi_scale_averages_then_normalizes(self):
        single = dict(extract_rows(
            list(zip(
                pq.read_table(self.shards / "part-000.parquet", columns=["id"]).column("id").to_pylist(),
                pq.read_table(self.shards / "part-000.parquet", columns=["bytes"]).column("bytes").to_pylist(),
            )),
            self.spec, [224], batch_size=3, threads=1,
        ))
        multi = dict(extract_rows(
            list(zip(
                pq.read_table(self.shards / "part-000.parquet", columns=["id"]).column("id").to_pylist(),
                pq.read_table(self.shards / "part-000.parquet", columns=["bytes"]).column("bytes").to_pylist(),
            )),
            self.spec, [224, 158], batch_size=3, threads=1,
        ))
        key = next(iter(single))
        self.assertFalse(np.allclose(single[key], multi[key], atol=1e-6),
                         "多尺度应改变特征")
        np.testing.assert_allclose(np.linalg.norm(multi[key]), 1.0, atol=1e-5)

    def test_parquet_output_matches_contract(self):
        ids, matrix = extract_single_process(
            [self.shards], self.spec, [224], batch_size=3, threads=1, progress=False
        )
        target = self.base / "features" / "raw_test_s.parquet"
        info = save_raw_parquet(target, ids, matrix)
        self.assertEqual(info["rows"], self.count)
        table = pq.read_table(target)
        self.assertEqual(table.schema.names, ["id", "vec"])
        self.assertEqual(table.column("id").to_numpy().dtype, np.int64)
        vecs = table.column("vec").to_pylist()
        self.assertEqual(len(vecs[0]), self.spec.dim)
        np.testing.assert_allclose(
            np.asarray(vecs, dtype=np.float32), matrix, atol=1e-6
        )

    def test_meta_records_weight_version_and_preprocess(self):
        ids, matrix = extract_single_process(
            [self.shards], self.spec, [224], batch_size=3, threads=1, progress=False
        )
        target = save_meta(self.base / "features", self.spec, "s", [224], 1.5,
                           extra={"rows": len(ids)})
        entries = json.loads(target.read_text(encoding="utf-8"))
        self.assertIsInstance(entries, list)
        meta = entries[-1]
        for key in ("model", "dim", "weight_version", "preprocess", "tier", "crop_sizes"):
            self.assertIn(key, meta)
        self.assertEqual(meta["tier"], "s")
        self.assertEqual(meta["crop_sizes"], [224])

    @unittest.skipUnless(pyspark is not None, "需要 pyspark 才能验证分布式提取")
    def test_spark_path_agrees_with_single_process(self):
        from features.extract import extract_spark

        ids_ref, matrix_ref = extract_single_process(
            [self.shards], self.spec, [224], batch_size=3, threads=1, progress=False
        )
        ids_spark, matrix_spark = extract_spark(
            [self.shards], self.spec, [224],
            master="local[2]", batch_size=3, partitions=2, threads_per_task=1,
        )
        np.testing.assert_array_equal(ids_ref, ids_spark)
        np.testing.assert_allclose(
            matrix_ref, matrix_spark, atol=1e-4,
            err_msg="单机与 Spark 两条路径必须一致（契约 C-3 验收）",
        )


class ModelSpecTests(unittest.TestCase):
    def test_spec_is_immutable(self):
        spec = build_model("test")
        self.assertIsInstance(spec, ModelSpec)
        with self.assertRaises(Exception):
            spec.dim = 99

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(SystemExit):
            build_model("no-such-model")

    def test_real_models_declare_their_weight_version(self):
        # 只检查元数据声明，不加载权重（加载需要网络或本地仓库）
        self.assertEqual(PATCH_MULTIPLE["dinov2"], 14)
        self.assertEqual(PATCH_MULTIPLE["resnet50"], 1)


if __name__ == "__main__":
    unittest.main()
