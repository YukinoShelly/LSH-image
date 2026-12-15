"""E9's pure parts: seed derivation, config parsing, mean/std over five seeds.

The measurement itself needs a Spark context and the S tier, so what is tested
here is the bookkeeping that turns five runs per configuration into the
"均值 ± 标准差" the handbook asks for.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config
from experiments.e09_stability import (
    DEFAULT_CONFIGS,
    DEFAULT_SEED_OFFSETS,
    E09_FIELDS,
    default_seeds,
    geometry_seed,
    parse_configs,
    summarise_seeds,
)


def test_config() -> Config:
    return Config(
        seed=0,
        tier="S",
        tiers={"S": ["holidays"], "M": ["holidays"], "L": ["holidays"]},
        paths={"data_root": Path("/tmp/data"), "results_root": Path("/tmp/results"),
               "features_dir": Path("/tmp/data/features"), "figures_dir": Path("/tmp/figures")},
        feature={"model": "dinov2", "whiten_dim": 256},
        simhash={"bands": 128, "rows": 10, "multiprobe_m": 0},
        minhash={},
        mih={},
        index={"partitions": 8},
        query={"topk": 100, "chunk": 64},
    )


def row(b, r, m, seed, *, recall=0.95, cand=0.13, map_value=0.87, pos=0.9, elapsed=40.0):
    return {"b": b, "r": r, "m": m, "seed_base": seed, "recall": recall,
            "cand_rate": cand, "map": map_value, "pos_recall_at_100": pos,
            "elapsed_s": elapsed}


class DefaultSeedsTest(unittest.TestCase):
    def test_the_five_seeds_are_offsets_of_the_configured_base(self):
        project_like = test_config()
        self.assertEqual(default_seeds(project_like),
                         [project_like.seed + offset for offset in DEFAULT_SEED_OFFSETS])
        self.assertEqual(len(default_seeds(project_like)), 5)
        self.assertEqual(DEFAULT_SEED_OFFSETS[0], 0,
                         "偏移 0 必须在样本里：E2/E3 引用的那组几何就是一个样本")
        self.assertEqual(len(set(default_seeds(project_like))), 5)

    def test_the_project_base_seed_reproduces_the_e3_geometry(self):
        """The row for config.seed + 0 must be the geometry E3 recorded."""
        project = test_config()
        project = type(project)(**{**project.__dict__, "seed": 20240601})
        self.assertEqual(geometry_seed(project, 128, 10, default_seeds(project)[0]),
                         913909073725024845,
                         "metrics_e03.csv 的 seed 列就是它")


class GeometrySeedTest(unittest.TestCase):
    def test_the_geometry_seed_is_derived_from_the_base_seed_not_guessed(self):
        config = test_config()
        seeds = [geometry_seed(config, 128, 10, base) for base in default_seeds(config)]
        self.assertEqual(len(set(seeds)), 5, "五个基种子必须给出五个不同几何")
        # Deterministic: asking twice gives the same geometry.
        self.assertEqual(geometry_seed(config, 128, 10, 0), geometry_seed(config, 128, 10, 0))

    def test_the_same_base_and_params_reproduce_the_geometry(self):
        config = test_config()
        from dataclasses import replace

        from pipeline.build_index import params_from_config

        expected = params_from_config(replace(config, seed=3), "simhash", bands=64, rows=8).seed
        self.assertEqual(geometry_seed(config, 64, 8, 3), expected,
                         "E9 必须走契约 16.3 的派生规则，不能自己造种子")

    def test_different_params_give_different_geometry_for_the_same_base(self):
        config = test_config()
        self.assertNotEqual(geometry_seed(config, 128, 10, 0),
                            geometry_seed(config, 64, 8, 0))

    def test_base_seed_changes_the_geometry(self):
        config = test_config()
        self.assertNotEqual(geometry_seed(config, 128, 10, 0),
                            geometry_seed(config, 128, 10, 1))


class ParseConfigsTest(unittest.TestCase):
    def test_default_form_round_trips(self):
        text = ",".join(f"{b}x{r}+m{m}" for b, r, m in DEFAULT_CONFIGS)
        self.assertEqual(parse_configs(text), list(DEFAULT_CONFIGS))

    def test_spaces_and_semicolons_are_tolerated(self):
        self.assertEqual(parse_configs(" 128x10+m0 ; 64x8+m1 "),
                         [(128, 10, 0), (64, 8, 1)])

    def test_malformed_tokens_are_refused(self):
        for bad in ("128-10-0", "128x10", "+m0", "ax10+m0", ""):
            with self.subTest(config=bad):
                with self.assertRaises(ValueError):
                    parse_configs(bad)


class SummariseSeedsTest(unittest.TestCase):
    def test_mean_std_min_max_over_five_seeds(self):
        rows = [row(128, 10, 0, seed, map_value=value)
                for seed, value in enumerate([0.8700, 0.8720, 0.8710, 0.8730, 0.8715])]
        summary = summarise_seeds(rows)["128x10+m0"]
        self.assertEqual(summary["seeds"], 5)
        stats = summary["map"]
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 0.8715, places=6)
        self.assertEqual((stats["min"], stats["max"]), (0.87, 0.873))
        self.assertEqual(summary["map_spread"], 0.003)
        self.assertLess(stats["std"], 0.002)

    def test_population_std_not_sample_std(self):
        """The five seeds are the whole set, so pstdev (not stdev) is the honest spread."""
        import statistics

        values = [0.87, 0.871, 0.872, 0.873, 0.874]
        rows = [row(128, 10, 0, seed, map_value=value) for seed, value in enumerate(values)]
        stats = summarise_seeds(rows)["128x10+m0"]["map"]
        self.assertAlmostEqual(stats["std"], statistics.pstdev(values), places=6)
        self.assertGreater(stats["std"], statistics.pstdev(values) * 0.99)
        self.assertLess(stats["std"], statistics.stdev(values))

    def test_configs_are_summarised_separately(self):
        rows = [row(128, 10, 0, 0), row(128, 10, 1, 0, map_value=0.8715),
                row(64, 8, 0, 0, map_value=0.8663)]
        summary = summarise_seeds(rows)
        self.assertEqual(sorted(summary), ["128x10+m0", "128x10+m1", "64x8+m0"])
        self.assertAlmostEqual(summary["128x10+m1"]["map"]["mean"], 0.8715, places=6)

    def test_blank_metrics_are_skipped_rather_than_counted_as_zero(self):
        """m >= 1 rows leave R_hat blank; a blank must not drag a mean down."""
        rows = [row(128, 10, 1, 0, map_value=0.87), row(128, 10, 1, 1, map_value=None)]
        summary = summarise_seeds(rows)["128x10+m1"]
        self.assertEqual(summary["map"]["n"], 1)
        self.assertAlmostEqual(summary["map"]["mean"], 0.87, places=6)

    def test_a_single_seed_reports_zero_spread(self):
        summary = summarise_seeds([row(128, 10, 0, 0)])["128x10+m0"]
        self.assertEqual(summary["map"]["std"], 0.0)
        self.assertEqual(summary["map_spread"], 0.0)

    def test_empty_input_gives_an_empty_summary(self):
        self.assertEqual(summarise_seeds([]), {})


class ContractTest(unittest.TestCase):
    def test_the_header_carries_seed_and_outcome_columns(self):
        for field in ("b", "r", "m", "seed_base", "seed_geometry", "R_hat", "C_hat",
                      "recall", "recall_err", "cand_rate", "cand_rate_err", "map",
                      "pos_recall_at_100", "elapsed_s", "shuffle_write_bytes"):
            self.assertIn(field, E09_FIELDS)
        self.assertEqual(len(E09_FIELDS), len(set(E09_FIELDS)))


if __name__ == "__main__":
    unittest.main()
