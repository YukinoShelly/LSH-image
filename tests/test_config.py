"""Path configuration must be machine-independent (docs/路径约定.md §5).

``conf/config.yaml`` declares every root as ``${LSH_*:-default}`` so the same
file works on a developer machine, the experiment VM and any future host.  These
tests pin the expansion rules so a copy of the default layout keeps resolving the
same way on every platform.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import expand_path, load_config

HOME = Path(os.path.expanduser("~"))


class ExpandPathTest(unittest.TestCase):
    def test_plain_tilde_is_expanded(self):
        self.assertEqual(expand_path("~/data"), HOME / "data")

    def test_absolute_path_passes_through(self):
        self.assertEqual(expand_path("/var/tmp/lsh"), Path("/var/tmp/lsh"))

    def test_path_object_is_accepted(self):
        self.assertEqual(expand_path(Path("~/results")), HOME / "results")

    def test_missing_variable_falls_back_to_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LSH_TEST_ROOT", None)
            self.assertEqual(expand_path("${LSH_TEST_ROOT:-~/data}"), HOME / "data")

    def test_set_variable_wins_over_default(self):
        with mock.patch.dict(os.environ, {"LSH_TEST_ROOT": "/mnt/lsh"}):
            self.assertEqual(expand_path("${LSH_TEST_ROOT:-~/data}"), Path("/mnt/lsh"))

    def test_empty_variable_uses_default_with_colon(self):
        """``:-`` treats an empty value as unset, like a POSIX shell."""
        with mock.patch.dict(os.environ, {"LSH_TEST_ROOT": ""}):
            self.assertEqual(expand_path("${LSH_TEST_ROOT:-/fallback}"), Path("/fallback"))

    def test_empty_variable_is_kept_without_colon(self):
        """``-`` only falls back when the variable is unset."""
        with mock.patch.dict(os.environ, {"LSH_TEST_ROOT": ""}):
            self.assertEqual(expand_path("${LSH_TEST_ROOT-/fallback}"), Path(""))

    def test_default_may_contain_a_variable(self):
        with mock.patch.dict(os.environ, {"LSH_TEST_BASE": "/srv", "HOME": str(HOME)}):
            os.environ.pop("LSH_TEST_ROOT", None)
            self.assertEqual(
                expand_path("${LSH_TEST_ROOT:-$LSH_TEST_BASE/lsh}"), Path("/srv/lsh")
            )

    def test_default_may_contain_a_tilde(self):
        self.assertEqual(expand_path("${LSH_TEST_ABSENT:-~/figures}"), HOME / "figures")

    def test_bare_dollar_variable_still_works(self):
        with mock.patch.dict(os.environ, {"LSH_TEST_ROOT": "/opt/x"}):
            self.assertEqual(expand_path("$LSH_TEST_ROOT/sub"), Path("/opt/x/sub"))

    def test_unknown_bare_variable_stays_literal(self):
        """Bare ``${NAME}`` keeps ``os.path.expandvars`` behaviour: unset stays literal."""
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("LSH_TEST_NOWHERE", None)
            self.assertEqual(expand_path("${LSH_TEST_NOWHERE}"), Path("${LSH_TEST_NOWHERE}"))


class RepositoryConfigTest(unittest.TestCase):
    """The shipped conf/config.yaml must resolve on any machine."""

    def test_defaults_match_the_documented_layout(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in ("LSH_DATA_ROOT", "LSH_RESULTS_ROOT",
                         "LSH_FEATURES_DIR", "LSH_FIGURES_DIR"):
                os.environ.pop(name, None)
            cfg = load_config()
        self.assertEqual(cfg.data_root, HOME / "data")
        self.assertEqual(cfg.results_root, HOME / "results")
        self.assertEqual(cfg.features_dir, HOME / "data" / "features")
        self.assertEqual(cfg.figures_dir, HOME / "figures")

    def test_environment_override_reaches_the_config(self):
        with mock.patch.dict(os.environ, {"LSH_DATA_ROOT": "/mnt/lsh"}):
            cfg = load_config()
        self.assertEqual(cfg.data_root, Path("/mnt/lsh"))
        # derived paths follow the override instead of staying on the default
        self.assertEqual(cfg.tier_id_file("S"), Path("/mnt/lsh/tiers/S.txt"))

    def test_tier_and_datasets_are_normalised(self):
        cfg = load_config()
        self.assertIn(cfg.tier, cfg.tiers)
        self.assertEqual(cfg.datasets("s"), ["holidays", "caltech256"])

    def test_every_declared_path_is_a_path_object(self):
        cfg = load_config()
        for key, value in cfg.paths.items():
            self.assertIsInstance(value, Path, key)


if __name__ == "__main__":
    unittest.main()
