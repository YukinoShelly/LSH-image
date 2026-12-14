"""Configuration loading and seed derivation -- contract B-1.

Handbook §16.3: *every* random parameter must be derived from
``(config.seed, 族名, 参数)`` so that A's unit tests, B's RDD jobs and C's Flask
provider all rebuild the same hyperplanes and MinHash coefficients. This module is
the single entry point for that: :func:`derive_seed` delegates to
``lsh.simhash.derive_seed`` (blake2b, never ``hash()``), so the derivation itself
stays in A's package and there is exactly one implementation.

Usage:

    from common import load_config, derive_seed
    cfg = load_config()
    seed = derive_seed(cfg, "simhash", cfg.simhash["bands"], cfg.simhash["rows"])
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os
import re

__all__ = [
    "Config",
    "PROJECT_ROOT",
    "derive_seed",
    "expand_path",
    "load_config",
    "load_spark_conf",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "conf" / "config.yaml"
SPARK_CONFIG_PATH = PROJECT_ROOT / "conf" / "spark.yaml"

# ``${NAME:-default}`` / ``${NAME-default}``.  ``os.path.expandvars`` handles
# ``$NAME`` and ``${NAME}`` but leaves the ``:-`` form literal, so defaults are
# resolved here first (see docs/路径约定.md §5).
_DEFAULT_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:?)-([^}]*)\}")


def _replace_default(match: "re.Match[str]") -> str:
    """Shell-style fallback: ``:-`` applies on unset *or empty*, ``-`` only on unset."""
    name, colon, default = match.group(1), match.group(2), match.group(3)
    current = os.environ.get(name)
    if current is None or (colon and not current):
        return default
    return current


def expand_path(value: str | Path) -> Path:
    """Expand ``~``, environment variables and ``${VAR:-default}`` fallbacks.

    Resolution order — defaults first, so that a default may itself contain
    ``~`` or a variable, then ``$VAR`` / ``${VAR}``, then ``~``.  Nested
    defaults (``${A:-${B}}``) are not supported.  With ``LSH_DATA_ROOT`` unset
    and ``HOME=/home/male``::

        expand_path("~/data")                   -> /home/male/data
        expand_path("${LSH_DATA_ROOT:-~/data}") -> /home/male/data
        expand_path("$HOME/data")               -> /home/male/data
    """
    text = _DEFAULT_PATTERN.sub(_replace_default, str(value))
    text = os.path.expandvars(text)
    return Path(os.path.expanduser(text))


def _load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:                       # pragma: no cover
        raise SystemExit(
            "需要 PyYAML 才能读取配置文件：python -m pip install pyyaml"
        ) from exc
    if not path.is_file():
        raise SystemExit(f"配置文件不存在: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@dataclass(frozen=True)
class Config:
    """Parsed ``conf/config.yaml`` with every path already expanded."""

    seed: int
    tier: str
    tiers: dict[str, list[str]]
    paths: dict[str, Path]
    feature: dict[str, Any]
    simhash: dict[str, Any]
    minhash: dict[str, Any]
    mih: dict[str, Any]
    index: dict[str, Any]
    query: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def data_root(self) -> Path:
        return self.paths["data_root"]

    @property
    def results_root(self) -> Path:
        return self.paths["results_root"]

    @property
    def features_dir(self) -> Path:
        return self.paths["features_dir"]

    @property
    def figures_dir(self) -> Path:
        return self.paths["figures_dir"]

    def datasets(self, tier: str | None = None) -> list[str]:
        """Datasets that make up a tier, in the order the handbook lists them."""
        name = (tier or self.tier).upper()
        if name not in self.tiers:
            raise KeyError(f"未知档位 {name}，已配置: {sorted(self.tiers)}")
        return list(self.tiers[name])

    def parquet_dirs(self, tier: str | None = None) -> list[Path]:
        """Existing ``data/parquet/<dataset>`` directories of a tier."""
        base = self.data_root / "parquet"
        directories = [base / name for name in self.datasets(tier) if (base / name).is_dir()]
        if not directories:
            raise SystemExit(f"{base} 下没有档位 {tier or self.tier} 的数据")
        return directories

    def tier_id_file(self, tier: str | None = None) -> Path:
        return self.data_root / "tiers" / f"{(tier or self.tier).upper()}.txt"


def load_config(path: Path | str | None = None) -> Config:
    """Read ``conf/config.yaml`` (or the given file) into a :class:`Config`."""
    target = Path(path) if path is not None else CONFIG_PATH
    data = _load_yaml(target)
    paths = {
        key: expand_path(value)
        for key, value in (data.get("paths") or {}).items()
    }
    missing = {"data_root", "results_root", "features_dir", "figures_dir"} - set(paths)
    if missing:
        raise SystemExit(f"conf/config.yaml 缺少 paths: {sorted(missing)}")

    tiers = {str(key).upper(): list(value) for key, value in (data.get("tiers") or {}).items()}
    tier = str(data.get("tier", "S")).upper()
    if tier not in tiers:
        raise SystemExit(f"tier={tier} 不在 tiers 配置里: {sorted(tiers)}")

    return Config(
        seed=int(data.get("seed", 0)),
        tier=tier,
        tiers=tiers,
        paths=paths,
        feature=dict(data.get("feature") or {}),
        simhash=dict(data.get("simhash") or {}),
        minhash=dict(data.get("minhash") or {}),
        mih=dict(data.get("mih") or {}),
        index=dict(data.get("index") or {}),
        query=dict(data.get("query") or {}),
        raw=data,
    )


def load_spark_conf(path: Path | str | None = None) -> dict[str, Any]:
    """Read ``conf/spark.yaml`` (master, memory, eventLog, ...)."""
    target = Path(path) if path is not None else SPARK_CONFIG_PATH
    return _load_yaml(target)


def derive_seed(config: Config, *parts) -> int:
    """Derive a seed from ``(config.seed, family, params...)`` (handbook §16.3)."""
    from lsh.simhash import derive_seed as _derive

    if not parts:
        raise ValueError("derive_seed needs at least a family name")
    return _derive(int(config.seed), *parts)
