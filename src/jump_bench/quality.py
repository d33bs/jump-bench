"""Whole-image quality measurements: CP-Anywhere quality metrics and Dogscope."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cp_anywhere as cp
import numpy as np
from cp_anywhere import quality

PERMISSIVE_PROFILE = quality.QcProfile.from_criteria(
    name="jump-bench-metrics-only",
    version="1",
    criteria=[quality.QcCriterion("DNA", "PercentMaximal", maximum=100.0)],
)


@dataclass
class FieldQuality:
    """Raw quality measurements and the gate decision for one field.

    The gate uses a permissive profile so it never excludes a field here. It is
    kept as a separate record from the measurements.
    """

    rows: list[dict[str, object]] = field(default_factory=list)
    gate_status: str = ""
    gate_reasons: str = ""
    seconds: dict[str, float] = field(default_factory=dict)


def split_metric(name: str, channels: list[str]) -> tuple[str, str]:
    """Return ``(channel, metric_without_channel)`` for a quality column name.

    Channel names can sit before a trailing scale, for example
    ``ImageQuality_Correlation_DNA_20``. The channel with the longest name wins
    when one name contains another.
    """
    parts = name.split("_")
    for channel in sorted(channels, key=len, reverse=True):
        if channel in parts:
            parts.remove(channel)
            return channel, "_".join(parts)
    return "", name


def measure_quality(
    images: dict[str, np.ndarray], image_id: str, representation_id: str
) -> FieldQuality:
    """Run CP-Anywhere quality metrics and Dogscope on one field.

    Args:
        images: ``{channel: 2D uint16 array}`` for the representation.
        image_id: Field identifier.
        representation_id: Representation label stored with each row.

    Returns:
        Long-format rows, the gate status and timings.
    """
    channels = list(images)
    result = FieldQuality()
    start = time.perf_counter()
    report = quality.assess_image(images, PERMISSIVE_PROFILE, image_id=image_id)
    result.seconds["cp_anywhere_quality"] = time.perf_counter() - start
    result.gate_status = quality.Status(report.status).name
    result.gate_reasons = ";".join(str(reason) for reason in report.reasons)
    for metric, value in report.metrics.items():
        channel, base = split_metric(metric, channels)
        result.rows.append(
            {
                "image_id": image_id,
                "representation_id": representation_id,
                "source": "cp_anywhere",
                "channel": channel,
                "metric": base,
                "value": float(value),
            },
        )
    start = time.perf_counter()
    dog = cp.measure_dog(images, image_id=image_id)
    result.seconds["dogscope"] = time.perf_counter() - start
    for metric, value in dog.features["Image"].items():
        channel, base = split_metric(metric, channels)
        result.rows.append(
            {
                "image_id": image_id,
                "representation_id": representation_id,
                "source": "dogscope",
                "channel": channel,
                "metric": base,
                "value": float(value),
            },
        )
    return result
