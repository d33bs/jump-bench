"""High-level steps: segmentation tuning, run context, warehouse inputs."""

from __future__ import annotations

import json
import pickle
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import psutil

from jump_bench import apr as aprmod
from jump_bench import data, pipeline, reference, segmentation
from jump_bench.config import Config, DataPaths, channel_names

if TYPE_CHECKING:
    from cp_anywhere import autosegment

PACKAGES = (
    "cp-anywhere",
    "dogscope",
    "pycytominer",
    "duckdb",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-image",
    "scikit-learn",
    "tifffile",
    "umap-learn",
    "pillow",
    "imagecodecs",
)


def software_versions() -> dict[str, str]:
    """Versions of the packages that matter for reproducibility."""
    versions = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def git_revision(repo: Path) -> dict[str, str]:
    """Commit and dirty state of the repository that produced a run."""

    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": "yes" if run("status", "--porcelain") else "no",
    }


def hardware_description() -> dict[str, object]:
    """CPU, memory and OS of the machine."""
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor()
    return {
        "hostname": platform.node(),
        "system": f"{platform.system()} {platform.release()}",
        "cpu": cpu,
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
    }


def experiment_record(
    config: Config, run_id: str, repo: Path, extra: dict[str, object] | None = None
) -> dict[str, object]:
    """One ``experiments`` row: dataset, configuration, software, hardware."""
    return {
        "run_id": run_id,
        "experiment_id": config["experiment_id"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": json.dumps(config["dataset"], sort_keys=True),
        "configuration": json.dumps(config, sort_keys=True, default=str),
        "software": json.dumps(software_versions(), sort_keys=True),
        "hardware": json.dumps(hardware_description(), sort_keys=True),
        "git": json.dumps(git_revision(repo), sort_keys=True),
        **(extra or {}),
    }


def select_apr_feature_wells(config: Config, wells_meta: pd.DataFrame) -> list[str]:
    """Wells that get full features for the APR conditions B and C.

    All wells of perturbations replicated on the plate, plus a seeded sample of
    negative-control wells.
    """
    settings = config["apr"]["feature_wells"]
    control = config["dataset"]["negative_control_jcp"]
    chosen: set[str] = set()
    if settings.get("replicated_perturbations"):
        replicated = wells_meta[
            (wells_meta["n_replicates"] > 1) & (wells_meta["jcp2022"] != control)
        ]
        chosen |= set(replicated["well"])
    controls = sorted(wells_meta.loc[wells_meta["jcp2022"] == control, "well"])
    rng = np.random.default_rng(int(settings["seed"]))
    count = min(int(settings["negative_controls"]), len(controls))
    chosen |= {str(w) for w in rng.choice(controls, size=count, replace=False)}
    return sorted(chosen)


def apr_feature_fields(
    config: Config, table: pd.DataFrame, wells_meta: pd.DataFrame
) -> frozenset[str]:
    """Fields that get full features for the APR conditions B and C."""
    wells = set(select_apr_feature_wells(config, wells_meta))
    sites = {int(s) for s in config["apr"]["feature_wells"]["sites"]}
    chosen = table[table["well"].isin(wells) & table["site"].isin(sites)]
    return frozenset(chosen["image_id"])


def load_tuning_images(
    config: Config,
    paths: DataPaths,
    table: pd.DataFrame,
    image_ids: list[str],
    illumination: dict[str, np.ndarray],
    apr_tolerance: int | None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """Read the tuning fields, optionally through APR, and correct illumination.

    Returns:
        ``(corrected, raw)`` image dictionaries keyed by image ID then channel.
    """
    channels = channel_names(config)
    indexed = table.set_index("image_id")
    corrected: dict[str, dict[str, np.ndarray]] = {}
    raws: dict[str, dict[str, np.ndarray]] = {}
    for image_id in image_ids:
        row = indexed.loc[image_id].to_dict()
        raw = data.read_field(row, channels).images
        if apr_tolerance is not None:
            raw = {
                n: aprmod.decode(aprmod.encode(raw[n], apr_tolerance).data)[0]
                for n in channels
            }
        raws[image_id] = raw
        corrected[image_id] = {
            n: data.illumination_correct(raw[n], illumination[n]) for n in channels
        }
    return corrected, raws


def tune_segmentation(
    config: Config, paths: DataPaths, workers: int = 1
) -> pd.DataFrame:
    """Tune AutoSegment on a sample of fields for the dense and each APR setting.

    Writes each selected configuration (pickle and JSON) and a Markdown review
    report under ``warehouse/segmentation`` and returns ``segmentation_runs``.
    """
    from concurrent.futures import ProcessPoolExecutor

    table = data.load_image_table(config, paths)
    wells = reference.plate_wells(config, paths)
    seg = config["segmentation"]
    fields = segmentation.select_tuning_fields(
        table,
        wells,
        int(seg["tuning_fields"]),
        config["dataset"]["negative_control_jcp"],
        int(seg["seed"]),
    )
    out_dir = paths.warehouse / "segmentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tuning_fields.json").write_text(json.dumps(fields, indent=2))
    jobs = [("seg_dense", None)] + [
        (f"seg_{c.id}", c.tolerance) for c in aprmod.configs_from(config)
    ]
    args = [
        (config, paths, table, fields, seg_id, tolerance) for seg_id, tolerance in jobs
    ]
    if workers <= 1:
        rows = [_tune_one(*a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_tune_one, *zip(*args, strict=True)))
    frame = pd.DataFrame(rows)
    frame.to_parquet(out_dir / "segmentation_runs.parquet", index=False)
    return frame


def _tune_one(
    config: Config,
    paths: DataPaths,
    table: pd.DataFrame,
    fields: list[str],
    seg_id: str,
    tolerance: int | None,
) -> dict[str, object]:
    """Tune one representation (runs in a worker process)."""
    illumination = data.load_illumination(config, paths)
    corrected, _ = load_tuning_images(
        config, paths, table, fields, illumination, tolerance
    )
    seg = config["segmentation"]
    record = segmentation.tune(
        corrected,
        seg["nuclei_channel"],
        seg["cells_channel"],
        float(config["dataset"]["pixel_size_um"]),
        int(seg["trials"]),
        int(seg["seed"]),
    )
    out_dir = paths.warehouse / "segmentation"
    with (out_dir / f"{seg_id}.pkl").open("wb") as handle:
        pickle.dump(record.result, handle)
    record.result.save(out_dir / f"{seg_id}.json")
    try:
        record.result.report(out_dir / f"{seg_id}_review.md", images=corrected)
    except Exception as error:
        (out_dir / f"{seg_id}_review.error.txt").write_text(
            f"{type(error).__name__}: {error}"
        )
    return segmentation.describe_run(record, seg_id)


def load_segmenters(
    paths: DataPaths, config: Config, dense_only: bool = False
) -> dict[str, autosegment.AutoSegmentResult]:
    """Load the tuned segmentation settings written by ``tune_segmentation``.

    ``dense_only`` skips the settings tuned on APR images (a run that never
    segments reconstructed images does not need them).
    """
    out_dir = paths.warehouse / "segmentation"
    ids = ["seg_dense"]
    if not dense_only:
        ids += [f"seg_{c.id}" for c in aprmod.configs_from(config)]
    result = {}
    for seg_id in ids:
        with (out_dir / f"{seg_id}.pkl").open("rb") as handle:
            result[seg_id] = pickle.load(handle)
    return result


def build_context(
    config: Config,
    paths: DataPaths,
    run_id: str,
    output_root: Path | None = None,
    table: pd.DataFrame | None = None,
    apr_fields: frozenset[str] | None = None,
    **options: bool,
) -> pipeline.RunContext:
    """Assemble the shared inputs for a processing run.

    ``apr_fields`` limits which fields get APR-condition features (all when None).
    """
    table = table if table is not None else data.load_image_table(config, paths)
    return pipeline.RunContext(
        config=config,
        paths=paths,
        run_id=run_id,
        table=table,
        illumination=data.load_illumination(config, paths),
        segmenters=load_segmenters(
            paths, config, dense_only=bool(options.get("skip_independent_segmentation"))
        ),
        apr_configs=aprmod.configs_from(config),
        output_root=output_root or paths.warehouse,
        channels=channel_names(config),
        apr_feature_fields=apr_fields,
        **options,
    )


def python_command() -> str:
    """The interpreter running this workflow (recorded in run logs)."""
    return sys.executable
