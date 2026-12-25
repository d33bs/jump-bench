"""Plate metadata and the published CellProfiler profiles for the same plate."""

from __future__ import annotations

import hashlib
import urllib.request
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

    from jump_bench.config import Config, DataPaths

DATASETS_COMMIT = "016e865fa0691244e0860943e41c7d6a88ed2580"
TARGET_COMMIT = "40ce99d43f0654947cd990845652654902cd008f"
RAW = "https://raw.githubusercontent.com"
DATASETS_URL = f"{RAW}/jump-cellpainting/datasets/{DATASETS_COMMIT}/metadata"
TARGET_URL = f"{RAW}/jump-cellpainting/JUMP-Target/{TARGET_COMMIT}"
METADATA_FILES = {
    "well.csv.gz": f"{DATASETS_URL}/well.csv.gz",
    "plate.csv.gz": f"{DATASETS_URL}/plate.csv.gz",
    "compound.csv.gz": f"{DATASETS_URL}/compound.csv.gz",
    "microscope_config.csv": f"{DATASETS_URL}/microscope_config.csv",
    "JUMP-Target-2_compound_metadata.tsv": (
        f"{TARGET_URL}/JUMP-Target-2_compound_metadata.tsv"
    ),
    "JUMP-Target-2_compound_platemap.tsv": (
        f"{TARGET_URL}/JUMP-Target-2_compound_platemap.tsv"
    ),
}
TIMEOUT_SECONDS = 120


def fetch_metadata(paths: DataPaths) -> pd.DataFrame:
    """Download pinned JUMP metadata files and record their checksums."""
    folder = paths.reference / "metadata"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, url in METADATA_FILES.items():
        target = folder / name
        if not target.exists():
            with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                target.write_bytes(response.read())
        rows.append(
            {
                "file": name,
                "url": url,
                "bytes": target.stat().st_size,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            },
        )
    return pd.DataFrame(rows)


def plate_wells(config: Config, paths: DataPaths) -> pd.DataFrame:
    """Perturbation for each well of the plate, with compound annotation.

    Returns columns ``well``, ``jcp2022``, ``inchikey``, ``pert_iname``,
    ``target_list``, ``is_negative_control`` and ``n_replicates`` (wells on the
    plate carrying the same perturbation).
    """
    dataset = config["dataset"]
    folder = paths.reference / "metadata"
    wells = pd.read_csv(folder / "well.csv.gz")
    wells = wells[
        (wells["Metadata_Source"] == dataset["source"])
        & (wells["Metadata_Plate"] == dataset["plate"])
    ]
    compounds = pd.read_csv(folder / "compound.csv.gz")[
        ["Metadata_JCP2022", "Metadata_InChIKey"]
    ]
    compounds = compounds.drop_duplicates("Metadata_JCP2022")
    target = pd.read_csv(folder / "JUMP-Target-2_compound_metadata.tsv", sep="\t")[
        ["InChIKey", "pert_iname", "target_list", "control_type"]
    ].drop_duplicates("InChIKey")
    frame = wells.rename(
        columns={"Metadata_Well": "well", "Metadata_JCP2022": "jcp2022"}
    )[["well", "jcp2022"]]
    frame = frame.merge(
        compounds, left_on="jcp2022", right_on="Metadata_JCP2022", how="left"
    )
    frame = frame.merge(
        target, left_on="Metadata_InChIKey", right_on="InChIKey", how="left"
    )
    frame = frame.rename(columns={"Metadata_InChIKey": "inchikey"})
    frame["is_negative_control"] = frame["jcp2022"] == dataset["negative_control_jcp"]
    frame["n_replicates"] = frame.groupby("jcp2022")["well"].transform("size")
    frame["row"] = frame["well"].str[0]
    frame["col"] = frame["well"].str[1:].astype(int)
    keep = [
        "well",
        "row",
        "col",
        "jcp2022",
        "inchikey",
        "pert_iname",
        "target_list",
        "control_type",
        "is_negative_control",
        "n_replicates",
    ]
    return frame[keep].sort_values("well").reset_index(drop=True)


def published_profiles(config: Config, paths: DataPaths) -> pd.DataFrame:
    """Published well-level CellProfiler profile (mean per well, not normalized)."""
    return pd.read_parquet(paths.reference / config["reference"]["profile_parquet"])


def published_image_counts(config: Config, paths: DataPaths) -> pd.DataFrame:
    """Published per-well object counts and image measurements (``backend`` CSV)."""
    return pd.read_csv(paths.reference / config["reference"]["backend_csv"])


def reference_path(paths: DataPaths, config: Config, key: str) -> Path:
    """Absolute path of a configured reference file."""
    return paths.reference / config["reference"][key]
