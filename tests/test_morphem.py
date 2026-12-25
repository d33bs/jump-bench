"""MorphEm pass: crop geometry, model transforms and the field loop (fake model)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from jump_bench import morphem, pipeline, workflow
from jump_bench.config import Config, DataPaths
from tests.conftest import NEGATIVE_CONTROL, build_plate

CHANNELS = ["AGP", "DNA"]
CROP = 32
WELLS = ("A01", "A02", "A03", "A04")
JCPS = [NEGATIVE_CONTROL, NEGATIVE_CONTROL, "JCP2022_P1", "JCP2022_P1"]


def test_cut_pads_outside_the_image_with_invalid_zeros() -> None:
    image = np.arange(100, dtype=np.float64).reshape(10, 10) + 1
    crop, valid = morphem.cut(image, 0, 0, 6)
    assert crop.shape == valid.shape == (6, 6)
    assert not valid[:3].any()
    assert not valid[:, :3].any()
    assert valid[3:, 3:].all()
    assert (crop[~valid] == 0).all()
    assert crop[3, 3] == image[0, 0]


def test_cut_fully_outside_gives_an_empty_valid_mask() -> None:
    crop, valid = morphem.cut(np.ones((10, 10)), -40, -40, 6)
    assert not valid.any()
    assert (crop == 0).all()


def test_to_uint8_keeps_255_for_saturation_only() -> None:
    crop = np.linspace(0.0, 1.0, 16).reshape(4, 4)
    valid = np.ones((4, 4), dtype=bool)
    saturated = np.zeros((4, 4), dtype=bool)
    saturated[0, 0] = True
    scaled = morphem.to_uint8(crop, valid, saturated)
    assert scaled[0, 0] == morphem.SATURATED_VALUE
    body = scaled[~saturated]
    assert body.max() == morphem.MAX_8BIT_BODY
    assert body.min() == 0


def test_to_uint8_flat_and_empty_crops_are_zero() -> None:
    valid = np.ones((4, 4), dtype=bool)
    none = np.zeros((4, 4), dtype=bool)
    assert not morphem.to_uint8(np.full((4, 4), 7.0), valid, none).any()
    assert not morphem.to_uint8(np.ones((4, 4)), none, none).any()


def _labels() -> tuple[np.ndarray, np.ndarray]:
    nuclei = np.zeros((80, 80), dtype=np.uint32)
    cells = np.zeros_like(nuclei)
    nuclei[2:6, 2:6] = 2  # at the image corner
    cells[0:40, 0:40] = 2  # too large for the crop
    nuclei[38:44, 38:44] = 1
    cells[30:52, 30:52] = 1  # fits in a 32 px crop around (41, 41)
    return nuclei, cells


def test_build_crops_reports_geometry_per_object() -> None:
    nuclei, cells = _labels()
    rng = np.random.default_rng(0)
    images = {n: rng.random((80, 80)) for n in CHANNELS}
    hot = {n: np.zeros((80, 80), dtype=bool) for n in CHANNELS}
    hot["DNA"][41, 41] = True
    result = morphem.build_crops(images, hot, nuclei, cells, CHANNELS, CROP)
    meta = result.meta.set_index("object_id")
    assert result.pixels.shape == (2, 2, CROP, CROP)
    assert result.pixels.dtype == np.uint8
    assert bool(meta.loc[1, "cell_contained"]) is True
    assert bool(meta.loc[2, "cell_contained"]) is False
    assert meta.loc[1, "pad_fraction"] == 0
    assert meta.loc[2, "pad_fraction"] > 0
    assert meta.loc[1, "nucleus_area"] == 36
    assert meta.loc[1, "cell_area"] == 22 * 22
    assert meta.loc[1, "saturated_fraction"] > 0
    assert meta.loc[2, "saturated_fraction"] == 0
    first = result.meta["object_id"].tolist().index(1)
    assert (result.pixels[first, CHANNELS.index("DNA")] == 255).sum() == 1
    assert (result.pixels[first, CHANNELS.index("AGP")] == 255).sum() == 0


def test_build_crops_without_objects_is_empty() -> None:
    empty = np.zeros((20, 20), dtype=np.uint32)
    images = {n: np.ones((20, 20)) for n in CHANNELS}
    hot = {n: np.zeros((20, 20), dtype=bool) for n in CHANNELS}
    result = morphem.build_crops(images, hot, empty, empty, CHANNELS, CROP)
    assert len(result.meta) == 0
    assert result.pixels.shape == (0, 2, CROP, CROP)


def test_feature_names_put_the_channel_last() -> None:
    names = morphem.feature_names(["Mito", "AGP"])
    assert len(names) == 2 * morphem.EMBEDDING_DIM
    assert names[0] == "MorphEm_Feature0_Mito"
    assert names[morphem.EMBEDDING_DIM - 1] == "MorphEm_Feature383_Mito"
    assert names[morphem.EMBEDDING_DIM] == "MorphEm_Feature0_AGP"


def test_conditions_cover_apr_only_for_the_subset(config: Config) -> None:
    assert morphem.conditions_for(config, False) == ["A_dense"]
    assert morphem.conditions_for(config, True) == [
        "A_dense",
        "B_apr_tol016",
        "C_apr_tol016",
        "B_apr_tol256",
        "C_apr_tol256",
    ]


def test_noise_seed_is_stable_and_depends_on_the_key() -> None:
    assert morphem.noise_seed("a", 1) == morphem.noise_seed("a", 1)
    assert morphem.noise_seed("a", 1) != morphem.noise_seed("b", 1)
    assert morphem.noise_seed("a", 1) != morphem.noise_seed("a", 2)


# ---------------------------------------------------------- needs torch


def _fake_model() -> Any:  # noqa: ANN401
    torch = pytest.importorskip("torch")

    class Fake(torch.nn.Module):
        """Embeds a channel as per-quadrant means: cheap, position aware, no weights."""

        def forward_features(self, x: Any) -> dict[str, Any]:  # noqa: ANN401
            half = x.shape[-1] // 2
            parts = [
                x[:, :, :half, :half],
                x[:, :, :half, half:],
                x[:, :, half:, :half],
                x[:, :, half:, half:],
            ]
            base = torch.cat([p.mean(dim=(1, 2, 3))[:, None] for p in parts], dim=1)
            reps = morphem.EMBEDDING_DIM // 4
            return {"x_norm_clstoken": base.repeat(1, reps)}

    return Fake()


def test_card_transform_noises_only_saturated_pixels_and_normalizes() -> None:
    torch = pytest.importorskip("torch")
    size = morphem.MODEL_SIZE  # no resize: normalization is checked at native size
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, size=(3, 1, size, size)).astype(np.float32)
    pixels[0, 0, :4, :4] = 255
    out = morphem.card_transform(
        torch.from_numpy(pixels.copy()), torch.Generator().manual_seed(0)
    )
    assert out.shape == (3, 1, size, size)
    assert np.allclose(out.mean(dim=(2, 3)).numpy(), 0, atol=1e-4)
    assert np.allclose(out.std(dim=(2, 3), unbiased=False).numpy(), 1, atol=1e-3)
    # the same input and seed give the same output; a different seed changes crop 0 only
    again = morphem.card_transform(
        torch.from_numpy(pixels.copy()), torch.Generator().manual_seed(0)
    )
    other = morphem.card_transform(
        torch.from_numpy(pixels.copy()), torch.Generator().manual_seed(1)
    )
    assert torch.equal(out, again)
    assert not torch.equal(out[0], other[0])
    assert torch.equal(out[1:], other[1:])


def test_card_transform_resizes_small_crops_to_the_model_size() -> None:
    torch = pytest.importorskip("torch")
    batch = torch.rand(2, 1, CROP, CROP) * 254
    out = morphem.card_transform(batch, torch.Generator().manual_seed(0))
    assert out.shape == (2, 1, morphem.MODEL_SIZE, morphem.MODEL_SIZE)


def test_embedder_channels_match_separate_calls() -> None:
    pytest.importorskip("torch")
    embedder = morphem.Embedder(_fake_model(), "cpu", batch_size=2, seed=3)
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 255, size=(5, 2, CROP, CROP)).astype(np.uint8)
    joined = embedder.embed(pixels, "k")
    first = embedder.embed(pixels[:, :1], "k")
    second = embedder.embed(pixels[:, 1:], "k")
    width = morphem.EMBEDDING_DIM
    assert joined.shape == (5, 2 * width)
    assert not np.allclose(first, second)  # different inputs per channel
    assert np.allclose(joined[:, :width], first)
    assert np.allclose(joined[:, width:], second)


def test_embedder_is_deterministic_and_batch_size_free_without_saturation() -> None:
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 255, size=(7, 2, CROP, CROP)).astype(np.uint8)
    small = morphem.Embedder(_fake_model(), "cpu", batch_size=2, seed=3)
    large = morphem.Embedder(_fake_model(), "cpu", batch_size=64, seed=3)
    assert np.allclose(small.embed(pixels, "k"), large.embed(pixels, "k"), atol=1e-6)
    assert np.array_equal(small.embed(pixels, "k"), small.embed(pixels, "k"))


def test_embedder_without_cuda_refuses_the_gpu_default(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    with pytest.raises(RuntimeError, match="CUDA"):
        morphem.Embedder.load(tmp_path, batch_size=2, seed=0)


@pytest.fixture(scope="module")
def processed(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Config, DataPaths, pd.DataFrame, frozenset[str]]:
    """A four-well plate run through the main pipeline, with APR files kept."""
    from tests.conftest import config as config_fixture

    config = config_fixture.__wrapped__()  # ty: ignore[unresolved-attribute]
    config["apr"]["feature_wells"] = {
        "replicated_perturbations": True,
        "negative_controls": 1,
        "seed": 1,
        "sites": [1],
    }
    config["segmentation"]["tuning_fields"] = 3
    config["morphem"] = {
        "crop_size": CROP,
        "batch_size": 4,
        "seed": 1,
        "saturation_value": 65535,
    }
    paths = DataPaths(tmp_path_factory.mktemp("morphem") / "data")
    build_plate(paths, config, WELLS, JCPS, (1, 2))
    workflow.tune_segmentation(config, paths, workers=1)
    table = workflow.data.load_image_table(config, paths)
    wells_meta = workflow.reference.plate_wells(config, paths)
    apr_fields = workflow.apr_feature_fields(config, table, wells_meta)
    ctx = workflow.build_context(
        config, paths, "m1", apr_fields=apr_fields, write_apr_files=True
    )
    assert pipeline.run_fields(ctx, list(table["image_id"]), 2)["failed"] == 0
    return config, paths, table, apr_fields


def test_pass_writes_every_condition_and_resumes(
    processed: tuple[Config, DataPaths, pd.DataFrame, frozenset[str]],
) -> None:
    pytest.importorskip("torch")
    config, paths, table, apr_fields = processed
    embedder = morphem.Embedder(_fake_model(), "cpu", batch_size=4, seed=1)
    work = morphem.pending_work(config, paths, table, apr_fields)
    assert len(work) == len(table)
    messages: list[str] = []
    counts = morphem.run_pass(
        config, paths, embedder, work, prefetch=2, log=messages.append
    )
    assert counts["failed"] == 0
    assert counts["fields"] == len(table)
    assert morphem.pending_work(config, paths, table, apr_fields) == []

    channels = ["AGP", "DNA"]
    names = morphem.feature_names(channels)
    image_id = sorted(apr_fields)[0]
    base = pd.read_parquet(morphem.cells_path(paths, "A_dense", image_id))
    assert set(names) <= set(base.columns)
    labels = workflow.segmentation.load_masks(
        paths.warehouse
        / "masks"
        / "seg_dense"
        / image_id.split("__")[1]
        / f"{image_id}.npz"
    )
    assert len(base) == len(np.unique(labels["Nuclei"])) - 1
    assert (base["condition"] == "A_dense").all()
    assert np.isfinite(base[names].to_numpy()).all()
    tight = pd.read_parquet(morphem.cells_path(paths, "B_apr_tol016", image_id))
    loose = pd.read_parquet(morphem.cells_path(paths, "B_apr_tol256", image_id))
    assert tight["object_id"].tolist() == base["object_id"].tolist()  # same nuclei
    assert len(pd.read_parquet(morphem.cells_path(paths, "C_apr_tol016", image_id))) > 0
    gap = lambda frame: float(  # noqa: E731
        np.abs(frame[names].to_numpy() - base[names].to_numpy()).mean()
    )
    assert gap(tight) <= gap(loose) + 1e-6
    # fields outside the APR subset only get the baseline
    other = next(i for i in table["image_id"] if i not in apr_fields)
    assert not morphem.cells_path(paths, "B_apr_tol016", other).exists()
    timing = json.loads(
        (morphem.morphem_dir(paths) / "timing" / f"{image_id}.json").read_text()
    )
    assert set(timing["conditions"]) == set(morphem.conditions_for(config, True))


def test_pass_records_a_failing_field_and_goes_on(
    processed: tuple[Config, DataPaths, pd.DataFrame, frozenset[str]],
) -> None:
    pytest.importorskip("torch")
    config, paths, table, apr_fields = processed

    class Broken:
        def embed(self, pixels: np.ndarray, key: str) -> np.ndarray:
            raise ValueError("boom")

    target = paths.warehouse / "morphem" / "cells" / "A_dense"
    victim = next(target.glob("*/*.parquet"))
    image_id = victim.stem
    victim.unlink()
    work = morphem.pending_work(config, paths, table, apr_fields)
    counts = morphem.run_pass(
        config,
        paths,
        Broken(),  # ty: ignore[invalid-argument-type]
        work,
        prefetch=1,
        log=lambda _: None,
    )
    assert counts["failed"] == 1
    record = json.loads(
        (morphem.morphem_dir(paths) / "failures" / f"{image_id}.json").read_text()
    )
    assert "boom" in record["error"]
