"""Consolidate per-field records into Parquet tables and a DuckDB warehouse."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import pandas as pd

from jump_bench import data, reference
from jump_bench.config import Config, DataPaths

if TYPE_CHECKING:
    from collections.abc import Iterable

TABLE_DIR = "tables"
DATABASE = "jump_bench.duckdb"
FEATURE_SCOPES = ("Nuclei", "Cells", "Cytoplasm", "Image")
TABLE_NAMES = (
    "images",
    "image_quality",
    "quality_gate",
    "image_artifacts",
    "apr_fidelity",
    "apr_levels",
    "storage_baselines",
    "segmentation_field",
    "objects",
    "benchmarks",
    "failures",
    "field_status",
)


def read_done_records(
    run_dir: Path, image_ids: Iterable[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Concatenate the rows of every completed field record of a run."""
    wanted = set(image_ids) if image_ids is not None else None
    tables: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted((run_dir / "done").glob("*.json")):
        if wanted is not None and path.stem not in wanted:
            continue
        payload = json.loads(path.read_text())
        for name, rows in payload["tables"].items():
            tables[name].extend(rows)
    return dict(tables)


def write_tables(
    root: Path,
    tables: dict[str, list[dict[str, Any]]],
    extra: dict[str, pd.DataFrame] | None = None,
) -> dict[str, int]:
    """Write each table as Parquet under ``root/tables``; return row counts."""
    folder = root / TABLE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    frames.update(extra or {})
    for name, frame in frames.items():
        frame.to_parquet(folder / f"{name}.parquet", compression="zstd", index=False)
        counts[name] = len(frame)
    return counts


def images_table(config: Config, paths: DataPaths) -> pd.DataFrame:
    """``images``: plate, well, field, perturbation, dimensions and source locations."""
    table = data.load_image_table(config, paths)
    wells = reference.plate_wells(config, paths)
    merged = table.merge(wells, on=["well", "row", "col"], how="left")
    height, width = config["dataset"]["image_size"]
    merged["height"] = height
    merged["width"] = width
    merged["pixel_size_um"] = config["dataset"]["pixel_size_um"]
    merged["channels"] = ",".join(config["dataset"]["channels"])
    merged["source"] = config["dataset"]["source"]
    merged["batch"] = config["dataset"]["batch"]
    return merged.drop(columns=[c for c in merged.columns if c.startswith("path_")])


def build_database(
    root: Path, database: Path, extra_sql: Iterable[str] = ()
) -> dict[str, int]:
    """Create the DuckDB file with one table per Parquet table.

    Feature tables stay as Parquet files; :func:`connect` adds views over them
    with the current data root. DuckDB writes to a local scratch file that is
    then copied, because SQLite-style file locking is unreliable on SMB mounts.
    """
    scratch = Path(tempfile.gettempdir()) / f"{database.stem}.build.duckdb"
    scratch.unlink(missing_ok=True)
    counts: dict[str, int] = {}
    connection = duckdb.connect(str(scratch))
    try:
        for path in sorted((root / TABLE_DIR).glob("*.parquet")):
            connection.execute(
                f'CREATE TABLE "{path.stem}" AS SELECT * FROM read_parquet(?)',
                [str(path)],
            )
            counts[path.stem] = connection.execute(  # ty: ignore[not-subscriptable]
                f'SELECT count(*) FROM "{path.stem}"'
            ).fetchone()[0]
        for statement in extra_sql:
            connection.execute(statement)
        connection.execute("CHECKPOINT")
    finally:
        connection.close()
    database.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(scratch, database)
    scratch.unlink(missing_ok=True)
    return counts


def refresh_database(
    paths: DataPaths, results_dir: Path | None = None
) -> dict[str, int]:
    """Add result and benchmark tables to the warehouse and rebuild the database.

    Result CSV files become ``result_<name>``, benchmark CSV files become
    ``benchmark_<name>``. Run it again after any later step (benchmarks, crops).

    Returns:
        Row count per table in the rebuilt database.
    """
    folder = paths.warehouse / TABLE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    sources = {
        "result": results_dir or paths.reports / "results",
        "benchmark": paths.benchmarks,
    }
    for prefix, source in sources.items():
        for csv in sorted(source.glob("*.csv")) if source.exists() else []:
            pd.read_csv(csv).to_parquet(
                folder / f"{prefix}_{csv.stem}.parquet", compression="zstd", index=False
            )
        for parquet in sorted(source.glob("*.parquet")) if source.exists() else []:
            pd.read_parquet(parquet).to_parquet(
                folder / f"{prefix}_{parquet.stem}.parquet",
                compression="zstd",
                index=False,
            )
    return build_database(paths.warehouse, paths.warehouse / DATABASE)


def connect(paths: DataPaths, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Open the warehouse database and register views over the Parquet tables.

    The views ``engineered_features_<scope>`` read the per-field feature files
    for every condition, with columns matched by name. ``profile_<name>`` views read
    well profiles and ``morphem_cells_<condition>`` views read MorphEm cell embeddings.
    """
    scratch = Path(tempfile.gettempdir()) / f"{DATABASE}.session"
    shutil.copyfile(paths.warehouse / DATABASE, scratch)
    connection = duckdb.connect(str(scratch), read_only=False)
    for scope in FEATURE_SCOPES:
        pattern = paths.warehouse / "features" / "*" / scope / "*.parquet"
        if not any((paths.warehouse / "features").glob(f"*/{scope}/*.parquet")):
            continue
        connection.execute(
            f"CREATE OR REPLACE VIEW engineered_features_{scope.lower()} AS "
            f"SELECT * FROM read_parquet('{pattern}', union_by_name=true)",
        )
    profile_dir = paths.warehouse / "profiles"
    if profile_dir.exists():
        for path in sorted(profile_dir.glob("*.parquet")):
            connection.execute(
                f'CREATE OR REPLACE VIEW "profile_{path.stem}" AS '
                f"SELECT * FROM read_parquet('{path}')"
            )
    cell_root = paths.warehouse / "morphem" / "cells"
    if cell_root.exists():
        for condition in sorted(p.name for p in cell_root.iterdir() if p.is_dir()):
            connection.execute(
                f'CREATE OR REPLACE VIEW "morphem_cells_{condition}" AS '
                f"SELECT * FROM read_parquet('{cell_root / condition}/*/*.parquet')"
            )
    _ = read_only
    return connection


def warehouse_manifest(paths: DataPaths) -> dict[str, Any]:
    """Inventory of warehouse tables and artifact directories with sizes."""
    root = paths.warehouse
    inventory: dict[str, Any] = {"root": str(root), "tables": {}, "artifacts": {}}
    for path in sorted((root / TABLE_DIR).glob("*.parquet")):
        inventory["tables"][path.stem] = {
            "bytes": path.stat().st_size,
            "file": f"{TABLE_DIR}/{path.name}",
        }
    for name in ("jpeg", "apr", "masks", "features", "profiles", "crops"):
        folder = root / name
        if not folder.exists():
            continue
        files = [p for p in folder.rglob("*") if p.is_file()]
        inventory["artifacts"][name] = {
            "files": len(files),
            "bytes": sum(p.stat().st_size for p in files),
        }
    database = root / DATABASE
    if database.exists():
        inventory["database"] = {"file": DATABASE, "bytes": database.stat().st_size}
    return inventory
