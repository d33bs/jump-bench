"""Tuning sample, object tables and lossless masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from jump_bench import segmentation

SAMPLE = 5
SEED = 7


def _table() -> pd.DataFrame:
    rows = [
        {"image_id": f"P__{w}__s{s:02d}", "well": w}
        for w in ("A01", "A02", "A03", "A04")
        for s in (1, 2, 3)
    ]
    return pd.DataFrame(rows)


def _wells() -> pd.DataFrame:
    return pd.DataFrame(
        {"well": ["A01", "A02", "A03", "A04"], "jcp2022": ["NEG", "X", "Y", "NEG"]}
    )


def test_tuning_sample_is_reproducible_and_includes_controls() -> None:
    first = segmentation.select_tuning_fields(_table(), _wells(), SAMPLE, "NEG", SEED)
    again = segmentation.select_tuning_fields(_table(), _wells(), SAMPLE, "NEG", SEED)
    assert first == again
    assert len(first) == len(set(first)) == SAMPLE
    wells = {i.split("__")[1] for i in first}
    assert wells & {"A01", "A04"}


def test_tuning_sample_caps_at_available_fields() -> None:
    chosen = segmentation.select_tuning_fields(_table(), _wells(), 100, "NEG", SEED)
    assert len(chosen) == len(_table())


def test_object_table_describes_each_object() -> None:
    labels = np.zeros((20, 20), dtype=np.uint32)
    labels[0:4, 0:4] = 1
    labels[8:12, 8:14] = 2
    rows = segmentation.object_table({"Nuclei": labels}, "img", "seg", "m.npz")
    by_id = {r["object_id"]: r for r in rows}
    assert by_id[1]["area_px"] == 16
    assert by_id[1]["touches_border"]
    assert not by_id[2]["touches_border"]
    assert (
        by_id[2]["bbox_min_y"],
        by_id[2]["bbox_max_y"],
        by_id[2]["bbox_min_x"],
        by_id[2]["bbox_max_x"],
    ) == (8, 12, 8, 14)
    assert by_id[2]["object_uid"] == "img:Nuclei:2"


def test_masks_round_trip_exactly(tmp_path: Path) -> None:
    labels = {
        "Nuclei": np.arange(100, dtype=np.uint32).reshape(10, 10),
        "Cells": np.zeros((10, 10), dtype=np.uint32),
    }
    path = tmp_path / "a" / "m.npz"
    segmentation.save_masks(path, labels)
    restored = segmentation.load_masks(path)
    assert all(np.array_equal(labels[k], restored[k]) for k in labels)
    assert not list(path.parent.glob("*.tmp*"))


def test_border_touching_ignores_background() -> None:
    labels = np.zeros((6, 6), dtype=np.uint32)
    labels[0, 2] = 3
    labels[3, 3] = 4
    assert segmentation.border_touching(labels) == {3}
