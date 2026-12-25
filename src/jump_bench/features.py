"""Full engineered feature extraction with CP-Anywhere for one field."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cp_anywhere as cp
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

SCOPES = ("Nuclei", "Cells", "Cytoplasm")
CORE_FAMILIES = ("image_intensity", "object_intensity", "object_size_shape")
GRANULARITY_SUBSAMPLE = (
    0.5  # the JUMP production pipeline uses 0.5 for both subsampling factors
)
NUCLEI_NEIGHBOR_DISTANCE = 1


@dataclass
class FieldFeatures:
    """Single-object and image-level measurements for one field and condition."""

    objects: dict[str, pd.DataFrame] = field(default_factory=dict)
    image: dict[str, float] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    failures: list[dict[str, str]] = field(default_factory=list)


def _ids(labels: np.ndarray) -> np.ndarray:
    """Ascending object IDs present in a label image."""
    values = np.unique(labels)
    return values[values > 0]


def _align(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Align a per-object array to ``ids``.

    CP-Anywhere returns one value per object in ascending ID order. A result
    indexed by label (length ``max(id)``) is also accepted.
    """
    array = np.asarray(values, dtype=np.float64)
    if len(array) == len(ids):
        return array
    if len(ids) and len(array) >= int(ids.max()):
        return array[ids - 1]
    raise ValueError(f"cannot align {len(array)} values to {len(ids)} objects")


def _timed(name: str, out: FieldFeatures) -> _Timer:
    return _Timer(name, out)


class _Timer:
    """Context manager that records a stage's seconds and keeps going on error."""

    def __init__(self, name: str, out: FieldFeatures) -> None:
        self.name = name
        self.out = out
        self.start = 0.0

    def __enter__(self) -> _Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(
        self, _exc_type: object, exc: BaseException | None, _tb: object
    ) -> bool:
        self.out.seconds[self.name] = (
            self.out.seconds.get(self.name, 0.0) + time.perf_counter() - self.start
        )
        if exc is not None:
            self.out.failures.append(
                {"stage": self.name, "error": f"{type(exc).__name__}: {exc}"}
            )
            return True
        return False


def extract_features(  # noqa: C901, PLR0912
    images: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    image_id: str,
    texture_scales: tuple[int, ...] = (3, 5, 10),
    neighbor_distance: int = 5,
    granularity_length: int = 16,
    radial_bins: int = 4,
) -> FieldFeatures:
    """Measure every implemented CP-Anywhere feature family for one field.

    Families: intensity, size and shape (with Zernike), neighbors (cells adjacent
    and within a distance, nuclei within one pixel), Haralick texture,
    granularity, radial distribution and pairwise colocalization. Settings follow
    the JUMP production CellProfiler pipeline (granularity subsampling 0.5, no
    Costes thresholds, no radial Zernikes). A failing family is recorded in
    ``failures`` and does not stop the others.

    Args:
        images: Illumination-corrected float64 planes by channel.
        labels: Label images by scope (``Nuclei``, ``Cells``, ``Cytoplasm``).
        image_id: Field identifier.
        texture_scales: Haralick scales in pixels.
        neighbor_distance: Distance for the within-distance neighbor measures.
        granularity_length: Length of the granularity spectrum.
        radial_bins: Number of radial bins.

    Returns:
        Per-scope object tables (index ``object_id``) and image-level values.
    """
    out = FieldFeatures()
    ids = {scope: _ids(labels[scope]) for scope in SCOPES}
    columns: dict[str, dict[str, np.ndarray]] = {scope: {} for scope in SCOPES}
    for scope in SCOPES:
        out.image[f"Count_{scope}"] = float(len(ids[scope]))

    def add(scope: str, name: str, values: np.ndarray) -> None:
        columns[scope][name] = _align(values, ids[scope])

    with _timed("core", out):
        core = cp.measure(images, labels, image_id=image_id, families=CORE_FAMILIES)
        for scope in SCOPES:
            for name, values in core.features[scope].items():
                add(scope, name, np.asarray(values))
        out.image.update(
            {name: float(value) for name, value in core.features["Image"].items()}
        )
    with _timed("neighbors", out):
        # as in JUMP: cells adjacent and within a distance, nuclei within 1 pixel
        for scope, kwargs in (
            ("Cells", {}),
            ("Cells", {"neighbors_distances": {"Cells": neighbor_distance}}),
            ("Nuclei", {"neighbors_distances": {"Nuclei": NUCLEI_NEIGHBOR_DISTANCE}}),
        ):
            near = cp.measure(
                images,
                {scope: labels[scope]},
                image_id=image_id,
                families=("neighbors",),
                neighbors_scopes=(scope,),
                **kwargs,  # ty: ignore[invalid-argument-type]
            )
            for name, values in near.features[scope].items():
                add(scope, name, np.asarray(values))
    with _timed("texture", out):
        for scope, channel in itertools.product(SCOPES, images):
            result = cp.measure_texture(
                images[channel],
                labels[scope],
                image_name=channel,
                scales=texture_scales,
                wants_image_measurements=scope == "Cells",
            )
            for name, values in result.objects.items():
                add(scope, name, values)
            if scope == "Cells":
                out.image.update(
                    {name: float(value) for name, value in result.image.items()}
                )
    with _timed("granularity", out):
        object_sets = {scope: labels[scope] for scope in SCOPES}
        for channel, image in images.items():
            result = cp.measure_granularity(
                image,
                objects=object_sets,
                granular_spectrum_length=granularity_length,
                subsample_size=GRANULARITY_SUBSAMPLE,
                image_sample_size=GRANULARITY_SUBSAMPLE,
            )
            for index, value in enumerate(np.asarray(result.image), start=1):
                out.image[f"Granularity_{index}_{channel}"] = float(value)
            for scope in SCOPES:
                per_scale = np.asarray(result.objects[scope])
                if per_scale.size == 0:
                    continue
                for index in range(per_scale.shape[0]):
                    add(scope, f"Granularity_{index + 1}_{channel}", per_scale[index])
    with _timed("radial_distribution", out):
        for scope, channel in itertools.product(SCOPES, images):
            result = cp.measure_intensity_distribution(
                images[channel],
                labels[scope],
                image_name=channel,
                bin_count=radial_bins,
                zernikes="none",
            )
            for name, values in result.columns.items():
                add(scope, name, values)
    with _timed("colocalization", out):
        for scope in SCOPES:
            result = cp.measure_colocalization(
                images,
                objects=labels[scope],
                wants_image_measurements=scope == "Cells",
                wants_object_measurements=True,
                do_costes=False,  # the JUMP pipeline turns Costes off
            )
            for name, values in result.objects.items():
                add(scope, name, values)
            if scope == "Cells":
                out.image.update(
                    {name: float(value) for name, value in result.image.items()}
                )
    for scope in SCOPES:
        frame = pd.DataFrame(
            columns[scope], index=pd.Index(ids[scope], name="object_id")
        )
        out.objects[scope] = frame
    return out


def to_parquet_frame(
    frame: pd.DataFrame,
    condition_id: str,
    image_id: str,
    border_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Add the identifier columns (and the border flag) in front of a per-scope table.

    ``touches_border`` is True when the object's nucleus touches the image
    border. The published profiles leave those objects out of the measurements.
    """
    result = frame.reset_index()
    if border_ids is not None:
        result.insert(0, "touches_border", result["object_id"].isin(border_ids))
    result.insert(0, "image_id", image_id)
    result.insert(0, "condition_id", condition_id)
    return result


def write_parquet(frame: pd.DataFrame, path: Path) -> int:
    """Write a table atomically with zstd compression and return its size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, compression="zstd", compression_level=3, index=False)
    temporary.replace(path)
    return path.stat().st_size
