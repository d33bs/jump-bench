"""Adaptive particle (CPA-APR) conversion, reconstruction error, and storage cost.

CP-Anywhere's CPA-APR codec splits an image into square regions that share one
value when the region's values differ by at most an absolute ``tolerance``.
It is not LibAPR; the files are not interchangeable.
"""

from __future__ import annotations

import struct
import time
import zlib
from dataclasses import dataclass

import cp_anywhere as cp
import numpy as np
from skimage.metrics import structural_similarity

HEADER_BYTES = 23
HEADER_MAGIC = bytes.fromhex("4350414150520100")
MAX_UINT16 = 65535
KS_BINS = 4096


@dataclass(frozen=True)
class AprConfig:
    """One APR setting: an id used in tables, a label and the error bound."""

    id: str
    label: str
    tolerance: int


def configs_from(config: dict) -> list[AprConfig]:
    """Read APR settings from the plate configuration."""
    return [
        AprConfig(c["id"], c["label"], int(c["tolerance"]))
        for c in config["apr"]["configs"]
    ]


@dataclass(frozen=True)
class AprEncoding:
    """Encoded bytes and timing for one channel."""

    data: bytes
    particles: int
    encode_seconds: float


def encode(image: np.ndarray, tolerance: int) -> AprEncoding:
    """Encode one uint16 plane as CPA-APR."""
    start = time.perf_counter()
    data = cp.encode_apr(
        np.ascontiguousarray(image, dtype=np.uint16), tolerance=int(tolerance)
    )
    elapsed = time.perf_counter() - start
    return AprEncoding(
        data=data,
        particles=int(cp.inspect_apr(data).particle_count),
        encode_seconds=elapsed,
    )


def decode(data: bytes) -> tuple[np.ndarray, float]:
    """Decode CPA-APR bytes to a dense uint16 plane and the decode time."""
    start = time.perf_counter()
    image = cp.decode_apr(data)
    return image, time.perf_counter() - start


def lossless_dense_bytes(image: np.ndarray, level: int = 6) -> tuple[int, float]:
    """Size and time of a lossless compressed dense baseline.

    The 16-bit samples are split into a high-byte plane and a low-byte plane
    and deflated. This is a fixed, reproducible stand-in for compressed TIFF.
    """
    start = time.perf_counter()
    flat = np.ascontiguousarray(image, dtype="<u2").view(np.uint8).reshape(-1, 2)
    planes = np.ascontiguousarray(flat.T).tobytes()
    size = len(zlib.compress(planes, level))
    return size, time.perf_counter() - start


def reconstruction_metrics(
    original: np.ndarray, restored: np.ndarray
) -> dict[str, float]:
    """Compare a reconstructed plane with the original.

    Reports the maximum and RMS error, mean signed error, PSNR over the
    original dynamic range, SSIM, the share of changed pixels, and the
    Kolmogorov-Smirnov distance between the two intensity histograms.
    """
    a = original.astype(np.int64)
    b = restored.astype(np.int64)
    diff = b - a
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    low, high = int(a.min()), int(a.max())
    data_range = max(high - low, 1)
    psnr = float("inf") if mse == 0 else float(10 * np.log10(data_range**2 / mse))
    ssim = float(structural_similarity(original, restored, data_range=data_range))
    hist_a = (
        np.bincount(a.ravel() * KS_BINS // (MAX_UINT16 + 1), minlength=KS_BINS).cumsum()
        / a.size
    )
    hist_b = (
        np.bincount(b.ravel() * KS_BINS // (MAX_UINT16 + 1), minlength=KS_BINS).cumsum()
        / b.size
    )
    return {
        "max_abs_error": float(np.abs(diff).max()),
        "rmse": float(np.sqrt(mse)),
        "mean_error": float(diff.mean()),
        "psnr_db": psnr,
        "ssim": ssim,
        "fraction_changed": float(np.mean(diff != 0)),
        "ks_distance": float(np.abs(hist_a - hist_b).max()),
        "mean_intensity_original": float(a.mean()),
        "mean_intensity_restored": float(b.mean()),
    }


def particle_levels(data: bytes) -> dict[int, tuple[int, int]]:
    """Count particles and represented pixels by particle side length.

    Parses the documented CPA-APR v1 byte layout for a 2D plane. The package
    reports only the total particle count, so this gives the resolution
    distribution that the plan asks for.

    Returns:
        ``{side: (particle_count, represented_pixels)}`` for each side length.
    """
    if data[: len(HEADER_MAGIC)] != HEADER_MAGIC:
        raise ValueError("not a CPA-APR v1 payload")
    z_size, y_size, x_size = struct.unpack_from("<III", data, 8)
    rank = data[20]
    if rank != 2 or z_size != 1:  # noqa: PLR2004
        raise ValueError("particle_levels supports a single 2D plane")
    side = 1 << (max(y_size, x_size) - 1).bit_length()
    levels: dict[int, list[int]] = {}
    position = HEADER_BYTES
    stack: list[tuple[int, int, int]] = [(side, 0, 0)]
    while stack:
        size, y0, x0 = stack.pop()
        if size > 1:
            tag = data[position]
            position += 1
        else:
            tag = 0
        if tag == 0:
            position += 2
            area = min(size, y_size - y0) * min(size, x_size - x0)
            entry = levels.setdefault(size, [0, 0])
            entry[0] += 1
            entry[1] += area
            continue
        half = size // 2
        children = [
            (half, y0, x0),
            (half, y0, x0 + half),
            (half, y0 + half, x0),
            (half, y0 + half, x0 + half),
        ]
        # push in reverse so children pop in increasing (Y, X) order
        stack.extend(
            child
            for child in reversed(children)
            if child[1] < y_size and child[2] < x_size
        )
    if position != len(data):
        raise ValueError("trailing or missing bytes in CPA-APR payload")
    return {size: (count, area) for size, (count, area) in sorted(levels.items())}
