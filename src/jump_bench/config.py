"""Paths and configuration for the single-plate JUMP benchmark."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DATA_DIR_ENV = "JUMP_BENCH_DATA_DIR"
SHARED_DIR_ENV = "JUMP_BENCH_SHARED_DIR"
CONFIG_ENV = "JUMP_BENCH_CONFIG"
DEFAULT_DATA_DIR = "/mnt/bandicoot/jump-bench"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "cpg0016_plate.yaml"

Config = dict[str, Any]


def load_config(path: str | Path | None = None) -> Config:
    """Read the plate configuration YAML.

    Args:
        path: Config file. Defaults to the file named by ``JUMP_BENCH_CONFIG``,
            then to ``configs/cpg0016_plate.yaml``.

    Returns:
        The parsed configuration.
    """
    chosen = path or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG
    with Path(chosen).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def with_apr_tolerances(
    config: Config, tolerances: str | tuple[int, ...] | int
) -> Config:
    """Copy of ``config`` whose APR settings are the given tolerances.

    Used for exploratory sweeps. Ids follow the main settings: ``apr_tol016``,
    ``apr_tol128``, ``apr_tol1024``. Everything else, including the decision
    thresholds, stays as configured.
    """
    if isinstance(tolerances, str):
        values = [int(v) for v in tolerances.split(",") if v.strip()]
    elif isinstance(tolerances, int):
        values = [tolerances]
    else:
        values = [int(v) for v in tolerances]
    copy = {**config, "apr": {**config["apr"]}}
    copy["apr"]["configs"] = [
        {"id": f"apr_tol{value:03d}", "label": "sweep", "tolerance": value}
        for value in values
    ]
    return copy


@dataclass(frozen=True)
class DataPaths:
    """Directories under the persistent data root.

    ``shared_root`` points to another data root that holds the downloaded inputs
    (``raw``, ``reference`` and ``models``). It lets a second run of the same
    plate reuse them without copying and without symbolic links, which some
    network file systems do not support.
    """

    root: Path
    shared_root: Path | None = None

    @classmethod
    def from_env(cls, root: str | Path | None = None) -> DataPaths:
        """Use ``root``, then ``JUMP_BENCH_DATA_DIR``, then the default root.

        ``JUMP_BENCH_SHARED_DIR`` (optional) names the root that holds the inputs.
        """
        shared = os.environ.get(SHARED_DIR_ENV)
        return cls(
            Path(root or os.environ.get(DATA_DIR_ENV) or DEFAULT_DATA_DIR),
            Path(shared) if shared else None,
        )

    @property
    def inputs(self) -> Path:
        """Root of the downloaded inputs: the shared root when set, else the root."""
        return self.shared_root or self.root

    @property
    def models(self) -> Path:
        """Downloaded model weights."""
        return self.inputs / "models"

    @property
    def raw(self) -> Path:
        """Original source files, mirroring the S3 key layout."""
        return self.inputs / "raw"

    @property
    def reference(self) -> Path:
        """Published CellProfiler profiles and metadata."""
        return self.inputs / "reference"

    @property
    def warehouse(self) -> Path:
        """Derived artifacts and tables."""
        return self.root / "warehouse"

    @property
    def manifests(self) -> Path:
        """Source manifests and run records."""
        return self.root / "manifests"

    @property
    def benchmarks(self) -> Path:
        """Benchmark run outputs."""
        return self.root / "benchmarks"

    @property
    def reports(self) -> Path:
        """Full reports (the compact copy lives in the repository)."""
        return self.root / "reports"

    @property
    def cache(self) -> Path:
        """Scratch for temporary files."""
        return self.root / "cache"

    def ensure(self) -> None:
        """Create the standard directory tree."""
        for path in (
            self.raw,
            self.reference,
            self.manifests,
            self.benchmarks,
            self.reports,
            self.cache,
            self.warehouse / "jpeg",
            self.warehouse / "apr",
            self.warehouse / "masks",
            self.warehouse / "features",
        ):
            path.mkdir(parents=True, exist_ok=True)


def channel_names(config: Config) -> list[str]:
    """Channel names ordered by their JUMP channel number."""
    channels = config["dataset"]["channels"]
    return sorted(channels, key=lambda name: channels[name])
