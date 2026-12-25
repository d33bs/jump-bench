"""Shared fixtures: a tiny synthetic plate laid out like the real data root."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from jump_bench.config import Config, DataPaths

PLATE = "TESTPLATE"
SIZE = 256
WELLS = ("A01", "A02")
SITES = (1, 2)
CHANNELS = {"AGP": 1, "DNA": 2}
NEGATIVE_CONTROL = "JCP2022_NEG"
BASE_INTENSITY = 600.0
NUCLEUS_PEAK = 20000.0
CELL_PEAK = 9000.0
NOISE = 40.0


def make_field(seed: int) -> dict[str, np.ndarray]:
    """Draw round nuclei with a halo of cytoplasm signal (uint16)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    dna = np.full((SIZE, SIZE), BASE_INTENSITY)
    agp = np.full((SIZE, SIZE), BASE_INTENSITY)
    centers = [(60, 60), (60, 190), (130, 120), (200, 60), (200, 200)]
    for center_y, center_x in centers:
        cy = center_y + int(rng.integers(-8, 8))
        cx = center_x + int(rng.integers(-8, 8))
        distance = np.hypot(yy - cy, xx - cx)
        dna += NUCLEUS_PEAK * (distance < 13)
        agp += CELL_PEAK * (distance < 28) * (1 - distance / 40)
    dna += rng.normal(0, NOISE, dna.shape)
    agp += rng.normal(0, NOISE, agp.shape)
    return {
        "DNA": np.clip(dna, 0, 65535).astype(np.uint16),
        "AGP": np.clip(agp, 0, 65535).astype(np.uint16),
    }


@pytest.fixture
def config() -> Config:
    """Configuration for the synthetic plate (two channels, two APR settings)."""
    return {
        "experiment_id": "synthetic",
        "dataset": {
            "name": "synthetic",
            "bucket": "bucket",
            "prefix": "cpg",
            "source": "source_x",
            "batch": "batch1",
            "plate": PLATE,
            "measurement": "meas1",
            "plate_type": "TARGET2",
            "pixel_size_um": 0.6,
            "image_size": [SIZE, SIZE],
            "sites_per_well": len(SITES),
            "channels": CHANNELS,
            "negative_control_jcp": NEGATIVE_CONTROL,
        },
        "reference": {
            "profile_parquet": "source_x/profiles.parquet",
            "backend_csv": "source_x/backend.csv",
            "load_data_csv": "source_x/load_data.csv",
        },
        "illumination": {
            "directory": "source_x/images/batch1/illum/TESTPLATE",
            "mode": "Divide",
        },
        "segmentation": {
            "nuclei_channel": "DNA",
            "cells_channel": "AGP",
            "tuning_fields": 3,
            "trials": 3,
            "seed": 1,
        },
        "apr": {
            "configs": [
                {"id": "apr_tol016", "label": "conservative", "tolerance": 16},
                {"id": "apr_tol256", "label": "aggressive", "tolerance": 256},
            ],
            "lossless_tolerance": 0,
        },
        "features": {
            "texture_scales": [3],
            "granularity_spectrum": 4,
            "radial_bins": 4,
            "neighbor_distance": 5,
        },
        "profiles": {"aggregate_method": "mean"},
        "umap": {"n_neighbors": 3, "min_dist": 0.1, "seed": 1},
    }


def build_plate(
    data_paths: DataPaths,
    config: Config,
    wells: tuple[str, ...],
    jcps: list[str],
    sites: tuple[int, ...],
) -> None:
    """Write synthetic images, illumination functions and metadata files."""
    data_paths.ensure()
    rows = []
    folder = data_paths.raw / "source_x/images/batch1/images/meas1/Images"
    folder.mkdir(parents=True, exist_ok=True)
    for well_index, well in enumerate(wells):
        for site in sites:
            fields = make_field(well_index * 10 + site)
            row: dict[str, object] = {
                "Metadata_Plate": PLATE,
                "Metadata_Well": well,
                "Metadata_Site": site,
            }
            for name, number in CHANNELS.items():
                file_name = (
                    f"r01c{well_index + 1:02d}f{site:02d}p01-ch{number}sk1fk1fl1.tiff"
                )
                tifffile.imwrite(folder / file_name, fields[name], compression="zlib")
                row[f"URL_Orig{name}"] = (
                    f"s3://bucket/cpg/source_x/images/batch1/images/meas1/Images/{file_name}"
                )
            rows.append(row)
    reference = data_paths.reference / "source_x"
    reference.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(reference / "load_data.csv", index=False)
    illum = data_paths.raw / config["illumination"]["directory"]
    illum.mkdir(parents=True, exist_ok=True)
    for name in CHANNELS:
        np.save(
            illum / f"{PLATE}_Illum{name}.npy", np.ones((SIZE, SIZE), dtype=np.float32)
        )
    metadata = data_paths.reference / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    well_table = pd.DataFrame(
        {
            "Metadata_Source": "source_x",
            "Metadata_Plate": PLATE,
            "Metadata_Well": list(wells),
            "Metadata_JCP2022": jcps,
        },
    )
    with gzip.open(metadata / "well.csv.gz", "wt") as handle:
        well_table.to_csv(handle, index=False)
    unique = sorted(set(jcps))
    compounds = pd.DataFrame(
        {"Metadata_JCP2022": unique, "Metadata_InChIKey": [f"KEY-{j}" for j in unique]}
    )
    with gzip.open(metadata / "compound.csv.gz", "wt") as handle:
        compounds.to_csv(handle, index=False)
    pd.DataFrame(
        {
            "InChIKey": [f"KEY-{j}" for j in unique],
            "pert_iname": [
                "DMSO" if j == NEGATIVE_CONTROL else j.lower() for j in unique
            ],
            "target_list": [
                None if j == NEGATIVE_CONTROL else "EGFR|KIT" if i % 2 else "ABL1"
                for i, j in enumerate(unique)
            ],
            "control_type": [
                "negcon" if j == NEGATIVE_CONTROL else None for j in unique
            ],
        },
    ).to_csv(metadata / "JUMP-Target-2_compound_metadata.tsv", sep="\t", index=False)


@pytest.fixture
def paths(tmp_path: Path, config: Config) -> DataPaths:
    """A data root holding the synthetic plate, illumination and metadata."""
    data_paths = DataPaths(tmp_path / "data")
    build_plate(data_paths, config, WELLS, [NEGATIVE_CONTROL, "JCP2022_TREAT"], SITES)
    return data_paths
