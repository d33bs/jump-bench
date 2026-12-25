"""Whole-image quality rows from CP-Anywhere and Dogscope."""

from __future__ import annotations

from jump_bench import quality
from tests.conftest import make_field


def test_split_metric_finds_the_channel() -> None:
    channels = ["DNA", "AGP", "Mito"]
    assert quality.split_metric("ImageQuality_Correlation_DNA_20", channels) == (
        "DNA",
        "ImageQuality_Correlation_20",
    )
    assert quality.split_metric("DoG_BrightBlobCount_Mito", channels) == (
        "Mito",
        "DoG_BrightBlobCount",
    )
    assert quality.split_metric("Threshold_Foreground", channels) == (
        "",
        "Threshold_Foreground",
    )


def test_measure_quality_returns_both_sources_without_excluding() -> None:
    result = quality.measure_quality(make_field(1), "img", "dense")
    sources = {row["source"] for row in result.rows}
    assert sources == {"cp_anywhere", "dogscope"}
    assert result.gate_status == "PASS"
    assert {row["channel"] for row in result.rows} >= {"DNA", "AGP"}
    assert all(isinstance(row["value"], int | float) for row in result.rows)
    assert set(result.seconds) == {"cp_anywhere_quality", "dogscope"}
