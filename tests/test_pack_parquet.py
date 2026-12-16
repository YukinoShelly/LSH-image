"""C-2 acceptance: the packing contract (16.1) and its deliverables.

The handbook's acceptance line is "数量与官方一致；每个 Holidays 查询至少一个正例；
id 无重复". The first part needs the real datasets, so this test builds a miniature
dataset with the same shape (Holidays ``images/`` + ``groundtruth.json``, Caltech
``256_ObjectCategories/``, optional Copydays attack folders) and checks every
invariant the real run must also satisfy.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from pyarrow import parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_prep.pack_parquet as packing

CONTRACT_COLUMNS = ["id", "src", "group", "is_query", "attack", "bytes"]


def write_image(path: Path, size=(320, 200), colour=(30, 90, 150)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path, format="JPEG", quality=90)


def build_holidays(directory: Path) -> None:
    images = directory / "images"
    # group 1000: one query + two positives; group 1001: one query + one positive
    for name in ("100000.jpg", "100001.jpg", "100002.jpg", "100100.jpg", "100101.jpg"):
        write_image(images / name)
    truth = {
        "0": {"query": "100000.jpg", "similar": ["100001.jpg", "100002.jpg"]},
        "1": {"query": "100100.jpg", "similar": ["100101.jpg"]},
    }
    (directory / "groundtruth.json").write_text(json.dumps(truth), encoding="utf-8")


def build_caltech(directory: Path) -> None:
    for relative in ("001.ak47/a1.jpg", "001.ak47/a2.jpg", "002.umbrella/b1.jpg"):
        write_image(directory / "256_ObjectCategories" / relative, colour=(200, 120, 40))


def build_copydays(directory: Path) -> None:
    write_image(directory / "original" / "photo1.jpg")
    write_image(directory / "crop" / "photo1.jpg", size=(160, 120))
    write_image(directory / "jpeg_quality" / "photo1.jpg")


class PackingContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.holidays = base / "holidays"
        cls.caltech = base / "caltech"
        cls.copydays = base / "copydays"
        build_holidays(cls.holidays)
        build_caltech(cls.caltech)
        build_copydays(cls.copydays)
        cls.data_root = base / "data"
        cls.results_root = base / "results"
        exit_code = packing.main(
            [
                "--holidays", str(cls.holidays),
                "--caltech", str(cls.caltech),
                "--copydays", str(cls.copydays),
                "--data-root", str(cls.data_root),
                "--results-root", str(cls.results_root),
                "--workers", "2",
            ]
        )
        assert exit_code == 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def read_all(self, dataset: str) -> "pq.Table":
        import pyarrow as pa

        directory = self.data_root / "parquet" / dataset
        tables = [pq.read_table(path) for path in sorted(directory.glob("part-*.parquet"))]
        self.assertTrue(tables, f"{dataset} 没有产出分片")
        return pa.concat_tables(tables)

    def test_schema_matches_contract_16_1(self):
        table = self.read_all("holidays")
        self.assertEqual(table.schema.names, CONTRACT_COLUMNS)

    def test_each_dataset_gets_its_own_directory(self):
        for dataset in ("holidays", "caltech256", "copydays"):
            self.assertTrue((self.data_root / "parquet" / dataset).is_dir(), dataset)
            self.assertTrue(list((self.data_root / "parquet" / dataset).glob("part-*.parquet")))

    def test_counts_match_the_source(self):
        self.assertEqual(self.read_all("holidays").num_rows, 5)
        self.assertEqual(self.read_all("caltech256").num_rows, 3)
        self.assertEqual(self.read_all("copydays").num_rows, 3)

    def test_ids_are_globally_unique_and_prefixed(self):
        ids = np.concatenate(
            [self.read_all(name).column("id").to_numpy()
             for name in ("holidays", "caltech256", "copydays")]
        )
        self.assertEqual(len(ids), len(set(int(value) for value in ids)))
        holidays = self.read_all("holidays").column("id").to_numpy()
        self.assertTrue(np.all(holidays // packing.ID_SCALE == packing.DATASET_PREFIX["holidays"]))
        caltech = self.read_all("caltech256").column("id").to_numpy()
        self.assertTrue(np.all(caltech // packing.ID_SCALE == packing.DATASET_PREFIX["caltech256"]))

    def test_interference_is_group_minus_one(self):
        groups = self.read_all("caltech256").column("group").to_pylist()
        self.assertTrue(all(group == -1 for group in groups))

    def test_every_holidays_query_has_a_positive(self):
        ground_truth = json.loads((self.results_root / "gt_holidays.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ground_truth), 2, "两个组各一个查询")
        for query_id, positives in ground_truth.items():
            self.assertTrue(positives, f"查询 {query_id} 没有正例")
            self.assertNotIn(query_id, positives, "正例里不能包含查询自身")

    def test_copydays_ground_truth_records_attack_types(self):
        ground_truth = json.loads((self.results_root / "gt_copydays.json").read_text(encoding="utf-8"))
        self.assertEqual(len(ground_truth), 1)
        variants = next(iter(ground_truth.values()))
        self.assertEqual(sorted(variants.values()), ["crop", "jpeg"])

    def test_attack_column_is_empty_for_retrieval_datasets(self):
        for dataset in ("holidays", "caltech256"):
            attacks = self.read_all(dataset).column("attack").to_pylist()
            self.assertTrue(all(value == "" for value in attacks), dataset)
        attacks = set(self.read_all("copydays").column("attack").to_pylist())
        self.assertEqual(attacks, {"", "crop", "jpeg"})

    def test_tier_manifest_lists_every_id(self):
        tier_path = self.data_root / "tiers" / "S.txt"
        self.assertTrue(tier_path.is_file())
        listed = [int(line) for line in tier_path.read_text(encoding="utf-8").split()]
        self.assertEqual(len(listed), 11, "Holidays 5 + Caltech 3 + Copydays 3")
        self.assertEqual(len(set(listed)), 11)
        self.assertEqual(listed, sorted(listed))

    def test_thumbnails_and_map_cover_every_row(self):
        thumbnails = list((self.data_root / "thumbnails").glob("*.jpg"))
        self.assertEqual(len(thumbnails), 11)
        map_path = self.data_root / "thumbnails_map.json"
        self.assertTrue(map_path.is_file(), "缩略图映射应落在数据侧（docs/路径约定.md §6）")
        self.assertFalse((self.results_root / "thumbnails_map.json").exists())
        mapping = json.loads(map_path.read_text(encoding="utf-8"))
        self.assertEqual(len(mapping), 11)
        for value in mapping.values():
            # values are relative to the data root, i.e. to the map's own directory
            self.assertTrue((map_path.parent / value).is_file(), value)

    def test_packed_bytes_are_scaled_jpegs(self):
        table = self.read_all("holidays")
        import io

        for blob in table.column("bytes").to_pylist():
            with Image.open(io.BytesIO(blob)) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertLessEqual(min(image.size), packing.SHORT_SIDE)

    def test_manifest_records_the_run(self):
        manifest = json.loads((self.data_root / "parquet" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], CONTRACT_COLUMNS)
        self.assertEqual(manifest["total_rows"], 11)
        self.assertEqual(manifest["ground_truth"]["holidays"]["queries"], 2)
        self.assertIn("S", manifest["tiers"])


class PackingEdgeCaseTests(unittest.TestCase):
    def test_copydays_is_optional(self):
        records, stats = packing.copydays_records(None)
        self.assertEqual(records, [])
        self.assertFalse(stats["available"])

    def test_holidays_rejects_a_name_without_a_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "holidays"
            write_image(directory / "images" / "note-an-image.jpg")
            with self.assertRaises(SystemExit):
                packing.holidays_records(directory)

    def test_extra_tiers_are_strict_supersets_and_only_add_distractors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            build_holidays(base / "holidays")
            build_caltech(base / "caltech")
            write_image(base / "mir" / "im1.jpg")
            write_image(base / "coco" / "000000000001.jpg")
            packing.main(["--holidays", str(base / "holidays"), "--caltech", str(base / "caltech"),
                          "--mirflickr", str(base / "mir"), "--coco", str(base / "coco"),
                          "--data-root", str(base), "--results-root", str(base / "results"),
                          "--workers", "1"])
            s, m, large = [set(map(int, (base / f"tiers/{tier}.txt").read_text().splitlines()))
                           for tier in ("S", "M", "L")]
            self.assertTrue(s < m < large)
            for tier, members in zip(("S", "M", "L"), (s, m, large)):
                labels = pq.read_table(base / f"gt_{tier}.parquet")
                self.assertEqual(labels["id"].to_pylist(), sorted(members))
                self.assertNotIn("bytes", labels.column_names)
                self.assertEqual(sum(labels["is_query"].to_pylist()), 2)
            self.assertEqual(m - s, {40000000})
            self.assertEqual(large - m, {50000000})
            for src in ("mirflickr", "coco"):
                entry = pq.read_table(base / "parquet" / src).to_pylist()[0]
                self.assertEqual((entry["group"], entry["is_query"], entry["attack"]), (-1, False, ""))

    def test_attack_token_is_read_from_the_path(self):
        self.assertEqual(packing._attack_of(Path("data/crop/photo1.jpg")), "crop")
        self.assertEqual(packing._attack_of(Path("data/jpeg_quality/photo1.jpg")), "jpeg")
        self.assertEqual(packing._attack_of(Path("data/strong/photo1.jpg")), "strong")
        self.assertEqual(packing._attack_of(Path("data/original/photo1.jpg")), "")


if __name__ == "__main__":
    unittest.main()
