"""APR conversion: exact round trip, error bound and particle statistics."""

from __future__ import annotations

import numpy as np
import pytest

from jump_bench import apr

SIZE = 100
TOLERANCES = (0, 16, 256)
MAX_UINT16 = 65535


def _image(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((SIZE, SIZE))
    base[20:60, 30:70] = 20000
    base += rng.normal(0, 30, base.shape)
    return np.clip(base + 500, 0, MAX_UINT16).astype(np.uint16)


def test_lossless_round_trip_is_exact() -> None:
    image = _image()
    encoded = apr.encode(image, 0)
    restored, _ = apr.decode(encoded.data)
    assert np.array_equal(image, restored)


@pytest.mark.parametrize("tolerance", TOLERANCES)
def test_error_never_exceeds_tolerance(tolerance: int) -> None:
    image = _image(1)
    restored, _ = apr.decode(apr.encode(image, tolerance).data)
    metrics = apr.reconstruction_metrics(image, restored)
    assert metrics["max_abs_error"] <= tolerance
    assert 0.9 < metrics["ssim"] <= 1.0


def test_more_tolerance_means_fewer_particles() -> None:
    image = _image(2)
    counts = [apr.encode(image, tolerance).particles for tolerance in TOLERANCES]
    assert counts == sorted(counts, reverse=True)
    assert counts[-1] < counts[0]


@pytest.mark.parametrize("tolerance", TOLERANCES)
def test_particle_levels_cover_the_image(tolerance: int) -> None:
    encoded = apr.encode(_image(3), tolerance)
    levels = apr.particle_levels(encoded.data)
    assert sum(count for count, _ in levels.values()) == encoded.particles
    assert sum(area for _, area in levels.values()) == SIZE * SIZE


def test_particle_levels_rejects_other_payloads() -> None:
    with pytest.raises(ValueError, match="CPA-APR"):
        apr.particle_levels(b"not an apr file at all, just bytes")


def test_lossless_dense_baseline_is_smaller_for_flat_images() -> None:
    flat = np.full((SIZE, SIZE), 1000, dtype=np.uint16)
    size, _ = apr.lossless_dense_bytes(flat)
    assert size < flat.nbytes // 10


def test_configs_read_from_the_plate_config(config: dict) -> None:
    configs = apr.configs_from(config)
    assert [c.tolerance for c in configs] == [16, 256]
    assert configs[0].id == "apr_tol016"
