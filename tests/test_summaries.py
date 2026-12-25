"""Summaries on small synthetic tables."""

from __future__ import annotations

import pandas as pd
import pytest

from jump_bench import summaries


def test_storage_by_density_pools_channels_and_bins_fields() -> None:
    images = [f"img{i}" for i in range(10)]
    channels = ["A", "B"]
    baselines = pd.DataFrame(
        [
            {"image_id": i, "channel": c, "lossless_dense_bytes": 1000}
            for i in images
            for c in channels
        ]
    )
    # crowded fields (high nuclei count) compress worse
    fidelity = pd.DataFrame(
        [
            {
                "image_id": i,
                "apr_id": "apr_x",
                "channel": c,
                "apr_bytes": 250 if k < 5 else 1000,
            }
            for k, i in enumerate(images)
            for c in channels
        ]
    )
    segmentation = pd.DataFrame(
        {
            "image_id": images,
            "segmentation_id": "seg_dense",
            "nuclei_object_count": range(10),
        }
    )
    table = summaries.storage_by_density(
        baselines, fidelity, segmentation, "seg_dense", bins=2
    )
    assert len(table) == 2
    sparse, crowded = table.iloc[0], table.iloc[1]
    assert sparse["fields"] == crowded["fields"] == 5
    assert sparse["pooled_ratio"] == pytest.approx(4.0)
    assert crowded["pooled_ratio"] == pytest.approx(1.0)
    assert sparse["share_ratio_at_least_2"] == 1.0
    assert crowded["share_ratio_at_least_2"] == 0.0


def test_collapsed_images_flag_channels_below_the_tolerance() -> None:
    fidelity = pd.DataFrame(
        {
            "apr_id": "apr_t",
            "tolerance": 64,
            "channel": ["A", "A", "A"],
            "raw_bytes": 2000,  # 1000 pixels
            "particles": [900, 5, 400],
            "mean_intensity_original": [3000.0, 200.0, 2500.0],
        }
    )
    table = summaries.collapsed_images(fidelity)
    row = table.iloc[0]
    assert row["images"] == 3
    assert row["collapsed_images"] == 1
    assert row["median_mean_intensity_collapsed"] == 200.0
    assert row["median_mean_intensity_others"] == pytest.approx(2750.0)


def test_count_agreement_splits_wells_by_flags() -> None:
    wells = pd.DataFrame(
        {
            "cells_cp_anywhere": [100, 205, 300, 50],
            "cells_published": [100, 200, 300, 100],
            "flagged_fields": [0, 0, 0, 5],
        }
    )
    table = summaries.count_agreement(wells).set_index("wells")
    assert table.loc["all wells", "n_wells"] == 4
    assert table.loc["no flagged fields", "share_within_5_percent"] == 1.0
    assert table.loc["with flagged fields", "median_ratio"] == 0.5
    assert table.loc["all wells", "total_published"] == 700
