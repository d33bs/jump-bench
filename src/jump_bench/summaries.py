"""Plate-level summaries: storage, fidelity, quality, segmentation, speed."""

from __future__ import annotations

import numpy as np
import pandas as pd

QUALITY_FOCUS_METRIC = "ImageQuality_PowerLogLogSlope"
QUALITY_SATURATION_METRIC = "ImageQuality_PercentMaximal"
FOCUS_Z_THRESHOLD = -4.0
SATURATION_PERCENT = 0.1
MIN_OBJECTS = 10
MAD_SCALE = 1.4826
KEY_QUALITY_METRICS = (
    "ImageQuality_PowerLogLogSlope",
    "ImageQuality_FocusScore",
    "ImageQuality_PercentMaximal",
    "ImageQuality_MeanIntensity",
    "DoG_BrightBlobCount",
    "DoG_BrightBlobDensity",
)


def storage_summary(
    baselines: pd.DataFrame,
    fidelity: pd.DataFrame,
    artifacts: pd.DataFrame,
) -> pd.DataFrame:
    """Plate totals of bytes per representation, per channel and overall.

    Representations: original encoded TIFF, dense uint16, lossless compressed
    dense (byte-split deflate), lossless CPA-APR and each lossy CPA-APR setting.
    JPEG previews are reported on their own row because JPEG is for viewing.
    """
    rows = []
    for channel, group in baselines.groupby("channel"):
        rows.extend(
            [
                {
                    "representation": "source_tiff_lzw",
                    "channel": channel,
                    "bytes": group["source_tiff_bytes"].sum(),
                    "images": len(group),
                },
                {
                    "representation": "dense_uint16",
                    "channel": channel,
                    "bytes": group["raw_bytes"].sum(),
                    "images": len(group),
                },
                {
                    "representation": "lossless_dense_deflate",
                    "channel": channel,
                    "bytes": group["lossless_dense_bytes"].sum(),
                    "images": len(group),
                },
                {
                    "representation": "apr_lossless",
                    "channel": channel,
                    "bytes": group["apr_lossless_bytes"].sum(),
                    "images": len(group),
                },
            ],
        )
    for (apr_id, channel), group in fidelity.groupby(  # ty: ignore[not-iterable]
        ["apr_id", "channel"]
    ):
        rows.append(
            {
                "representation": apr_id,
                "channel": channel,
                "bytes": group["apr_bytes"].sum(),
                "images": len(group),
            }
        )
    jpeg = artifacts[
        (artifacts["kind"] == "jpeg_preview") & (artifacts["channel"] != "composite")
    ]
    for channel, group in jpeg.groupby("channel"):
        rows.append(
            {
                "representation": "jpeg_preview_q85",
                "channel": channel,
                "bytes": group["bytes"].sum(),
                "images": len(group),
            }
        )
    frame = pd.DataFrame(rows)
    overall = frame.groupby("representation", as_index=False).agg(
        bytes=("bytes", "sum"), images=("images", "sum")
    )
    overall.insert(1, "channel", "all")
    frame = pd.concat([frame, overall], ignore_index=True)
    reference = frame[frame["representation"] == "lossless_dense_deflate"].set_index(
        "channel"
    )["bytes"]
    source = frame[frame["representation"] == "source_tiff_lzw"].set_index("channel")[
        "bytes"
    ]
    frame["bytes_per_image"] = frame["bytes"] / frame["images"]
    frame["ratio_vs_lossless_dense"] = frame["channel"].map(reference) / frame["bytes"]
    frame["ratio_vs_source_tiff"] = frame["channel"].map(source) / frame["bytes"]
    return frame


def storage_by_density(
    baselines: pd.DataFrame,
    fidelity: pd.DataFrame,
    segmentation: pd.DataFrame,
    segmentation_id: str,
    bins: int = 5,
) -> pd.DataFrame:
    """Storage ratio against lossless dense, by how crowded the field is.

    Fields are put into equal-count bins by the number of nuclei found with
    ``segmentation_id``. For every APR setting and bin the table gives the pooled
    ratio (lossless dense bytes over APR bytes, summed over the five channels of
    each field), the median field ratio and the share of fields at or above 2.
    This is exploratory: the decision rests on the plate-wide ratio.
    """
    dense = baselines.groupby("image_id")["lossless_dense_bytes"].sum()
    apr = fidelity.groupby(["apr_id", "image_id"])["apr_bytes"].sum().reset_index()
    nuclei = segmentation[segmentation["segmentation_id"] == segmentation_id].set_index(
        "image_id"
    )["nuclei_object_count"]
    apr["lossless_dense_bytes"] = apr["image_id"].map(dense)
    apr["nuclei"] = apr["image_id"].map(nuclei)
    apr = apr.dropna(subset=["nuclei"])
    apr["field_ratio"] = apr["lossless_dense_bytes"] / apr["apr_bytes"]
    first = apr.drop_duplicates("image_id").copy()
    first["bin"] = pd.qcut(first["nuclei"], q=bins, labels=False, duplicates="drop")
    spans = first.groupby("bin")["nuclei"].agg(["min", "max"])
    apr["bin"] = apr["image_id"].map(first.set_index("image_id")["bin"])
    apr["nuclei_range"] = apr["bin"].map(
        {k: f"{v['min']:.0f}-{v['max']:.0f}" for k, v in spans.iterrows()}
    )
    table = apr.groupby(["apr_id", "bin", "nuclei_range"]).agg(
        fields=("image_id", "size"),
        median_nuclei=("nuclei", "median"),
        median_field_ratio=("field_ratio", "median"),
        share_ratio_at_least_2=("field_ratio", lambda v: float((v >= 2.0).mean())),  # noqa: PLR2004
        lossless=("lossless_dense_bytes", "sum"),
        apr_total=("apr_bytes", "sum"),
    )
    table["pooled_ratio"] = table["lossless"] / table["apr_total"]
    return (
        table.drop(columns=["lossless", "apr_total"])
        .reset_index()
        .sort_values(["apr_id", "bin"])
        .drop(columns="bin")
    )


def collapsed_images(
    fidelity: pd.DataFrame, max_particle_share: float = 0.01
) -> pd.DataFrame:
    """Channel images that APR reduces to almost nothing at each tolerance.

    A tolerance is an absolute intensity step. A dim or empty channel image is
    smaller than that step, so APR keeps only a few particles for the whole
    image. An image is called collapsed when it keeps fewer particles than
    ``max_particle_share`` of its pixels. The table gives, per setting and
    channel, how many images collapse and how bright they were.
    """
    frame = fidelity.copy()
    frame["pixels"] = frame["raw_bytes"] / 2  # 16-bit pixels
    frame["collapsed"] = frame["particles"] < max_particle_share * frame["pixels"]
    rows = []
    for (apr_id, channel), group in frame.groupby(  # ty: ignore[not-iterable]
        ["apr_id", "channel"]
    ):
        gone = group[group["collapsed"]]
        rows.append(
            {
                "apr_id": apr_id,
                "tolerance": group["tolerance"].iloc[0],
                "channel": channel,
                "images": len(group),
                "collapsed_images": len(gone),
                "collapsed_share": len(gone) / len(group),
                "median_mean_intensity_collapsed": float(
                    gone["mean_intensity_original"].median()
                )
                if len(gone)
                else float("nan"),
                "median_mean_intensity_others": float(
                    group.loc[~group["collapsed"], "mean_intensity_original"].median()
                ),
            }
        )
    return (
        pd.DataFrame(rows).sort_values(["tolerance", "channel"]).reset_index(drop=True)
    )


def count_agreement(wells: pd.DataFrame) -> pd.DataFrame:
    """Cell counts per well against the published counts, for all wells and by flag.

    ``wells`` needs ``cells_cp_anywhere``, ``cells_published`` and ``flagged_fields``.
    """
    rows = []
    views = {
        "all wells": wells,
        "no flagged fields": wells[wells["flagged_fields"] == 0],
        "with flagged fields": wells[wells["flagged_fields"] > 0],
    }
    for name, subset in views.items():
        both = subset.dropna(subset=["cells_cp_anywhere", "cells_published"])
        view = both[both["cells_published"] > 0]
        if view.empty:
            continue
        ratio = view["cells_cp_anywhere"] / view["cells_published"]
        rows.append(
            {
                "wells": name,
                "n_wells": len(view),
                "pearson": view["cells_cp_anywhere"].corr(view["cells_published"]),
                "spearman": view["cells_cp_anywhere"].corr(
                    view["cells_published"], method="spearman"
                ),
                "median_ratio": float(ratio.median()),
                "p05_ratio": float(ratio.quantile(0.05)),
                "p95_ratio": float(ratio.quantile(0.95)),
                "share_within_5_percent": float(((ratio - 1).abs() < 0.05).mean()),  # noqa: PLR2004
                "share_within_10_percent": float(((ratio - 1).abs() < 0.10).mean()),  # noqa: PLR2004
                "total_ours": int(view["cells_cp_anywhere"].sum()),
                "total_published": int(view["cells_published"].sum()),
            }
        )
    return pd.DataFrame(rows)


def fidelity_summary(fidelity: pd.DataFrame) -> pd.DataFrame:
    """Median and tail reconstruction error by APR setting and channel."""
    metrics = [
        "rmse",
        "max_abs_error",
        "psnr_db",
        "ssim",
        "fraction_changed",
        "ks_distance",
    ]
    grouped = fidelity.groupby(["apr_id", "tolerance", "channel"])
    medians = grouped[metrics].median().add_suffix("_median")
    worst = grouped[["rmse", "ks_distance"]].quantile(0.99).add_suffix("_p99")
    sizes = grouped.agg(
        images=("rmse", "size"),
        median_particles=("particles", "median"),
        median_apr_bytes=("apr_bytes", "median"),
    )
    summary = pd.concat([sizes, medians, worst], axis=1).reset_index()
    summary["median_size_ratio_vs_dense"] = (
        summary["median_apr_bytes"] / fidelity["raw_bytes"].median()
    )
    return summary


def particle_level_summary(
    levels: pd.DataFrame, fidelity: pd.DataFrame
) -> pd.DataFrame:
    """Share of particles and of represented pixels by particle side length."""
    grouped = levels.groupby(["apr_id", "side"], as_index=False).agg(
        particles=("particles", "sum"), pixels=("pixels", "sum")
    )
    totals = grouped.groupby("apr_id")[["particles", "pixels"]].transform("sum")
    grouped["particle_share"] = grouped["particles"] / totals["particles"]
    grouped["pixel_share"] = grouped["pixels"] / totals["pixels"]
    sample = (
        fidelity.groupby("apr_id")["particles"]  # ty: ignore[no-matching-overload]
        .median()
        .rename("median_particles_per_image")
        .reset_index()
    )
    return grouped.merge(sample, on="apr_id", how="left")


def quality_wide(quality: pd.DataFrame, representation: str = "dense") -> pd.DataFrame:
    """Field-by-metric table (columns ``metric__channel``) for one representation."""
    subset = quality[quality["representation_id"] == representation].copy()
    subset["name"] = subset["metric"] + "__" + subset["channel"].replace("", "all")
    return subset.pivot_table(
        index="image_id", columns="name", values="value", aggfunc="first"
    )


def quality_flags(quality: pd.DataFrame, segmentation: pd.DataFrame) -> pd.DataFrame:
    """Flags for fields that look out of focus, saturated or nearly empty.

    The flags are labels, not exclusions. The rules are:
    ``low_focus_<channel>`` (robust z of the power log-log slope below -4
    within the plate), ``saturated_<channel>`` (more than 0.1 percent of pixels
    at the maximum) and ``few_objects`` (fewer than 10 nuclei).
    """
    wide = quality_wide(quality, "dense")
    rows: list[dict[str, object]] = []
    for column in wide.columns:
        metric, channel = column.split("__", 1)
        if metric == QUALITY_FOCUS_METRIC:
            values = wide[column]
            center = values.median()
            scale = MAD_SCALE * (values - center).abs().median()
            if scale > 0:
                z = (values - center) / scale
                rows.extend(
                    {
                        "image_id": i,
                        "flag": f"low_focus_{channel}",
                        "value": float(z[i]),
                        "rule": f"robust z < {FOCUS_Z_THRESHOLD}",
                    }
                    for i in z.index[z < FOCUS_Z_THRESHOLD]
                )
        if metric == QUALITY_SATURATION_METRIC:
            values = wide[column]
            rows.extend(
                {
                    "image_id": i,
                    "flag": f"saturated_{channel}",
                    "value": float(values[i]),
                    "rule": f"percent maximal > {SATURATION_PERCENT}",
                }
                for i in values.index[values > SATURATION_PERCENT]
            )
    dense = segmentation[segmentation["segmentation_id"] == "seg_dense"]
    few = dense[dense["nuclei_object_count"] < MIN_OBJECTS]
    rows.extend(
        {
            "image_id": r.image_id,
            "flag": "few_objects",
            "value": float(r.nuclei_object_count),
            "rule": f"nuclei < {MIN_OBJECTS}",
        }
        for r in few.itertuples()
    )
    return pd.DataFrame(rows, columns=["image_id", "flag", "value", "rule"])


def quality_shift(quality: pd.DataFrame) -> pd.DataFrame:
    """How APR reconstruction changes each whole-image quality metric.

    Compares each representation with the dense one field by field and reports
    the median relative change and the rank correlation across fields.
    """
    dense = quality[quality["representation_id"] == "dense"]
    key = ["image_id", "source", "channel", "metric"]
    base = dense.set_index(key)["value"]
    rows = []
    for rep, group in quality[quality["representation_id"] != "dense"].groupby(
        "representation_id"
    ):
        joined = (
            group.set_index(key)["value"]
            .to_frame("apr")
            .join(base.rename("dense"))
            .dropna()
            .reset_index()
        )
        for (source, channel, metric), part in joined.groupby(
            ["source", "channel", "metric"]
        ):
            denom = part["dense"].abs().clip(lower=1e-12)
            rel = ((part["apr"] - part["dense"]).abs() / denom).median()
            rho = (
                part["apr"].rank().corr(part["dense"].rank())
                if part["dense"].nunique() > 1
                else np.nan
            )
            rows.append(
                {
                    "representation_id": rep,
                    "source": source,
                    "channel": channel,
                    "metric": metric,
                    "median_relative_change": rel,
                    "spearman_with_dense": rho,
                    "fields": len(part),
                }
            )
    return pd.DataFrame(rows)


def segmentation_summary(segmentation: pd.DataFrame) -> pd.DataFrame:
    """Object counts, sizes and runtime by segmentation setting."""
    columns = {
        "fields": ("image_id", "nunique"),
        "median_nuclei": ("nuclei_object_count", "median"),
        "total_nuclei": ("nuclei_object_count", "sum"),
        "fields_without_nuclei": ("nuclei_object_count", lambda v: int((v == 0).sum())),
        "median_nucleus_area_px": ("nuclei_median_area", "median"),
        "median_cell_area_px": ("cells_median_area", "median"),
        "median_cell_coverage": ("cells_coverage_fraction", "median"),
        "median_border_touching_nuclei": ("nuclei_border_touching_count", "median"),
        "median_seconds": ("seconds", "median"),
        "p95_seconds": ("seconds", lambda v: float(np.quantile(v, 0.95))),
    }
    return segmentation.groupby("segmentation_id").agg(**columns).reset_index()


def segmentation_agreement(objects: pd.DataFrame) -> pd.DataFrame:
    """Object-count agreement of independent segmentations (C) with the baseline.

    Object identities are per image, so agreement is measured on counts and areas
    of nuclei in the same fields.
    """
    nuclei = objects[objects["compartment"] == "Nuclei"]
    counts = (
        nuclei.groupby(["image_id", "segmentation_id"])
        .agg(n=("object_id", "size"), median_area=("area_px", "median"))
        .reset_index()
    )
    base = counts[counts["segmentation_id"] == "seg_dense"].set_index("image_id")
    rows = []
    for seg_id, group in counts[counts["segmentation_id"] != "seg_dense"].groupby(
        "segmentation_id"
    ):
        part = group.set_index("image_id").join(base, rsuffix="_dense", how="inner")
        rows.append(
            {
                "segmentation_id": seg_id,
                "fields": len(part),
                "identical_count_fraction": float(
                    (part["n"] == part["n_dense"]).mean()
                ),
                "median_abs_count_difference": float(
                    (part["n"] - part["n_dense"]).abs().median()
                ),
                "count_correlation": float(part["n"].corr(part["n_dense"])),
                "median_area_relative_difference": float(
                    (
                        (part["median_area"] - part["median_area_dense"]).abs()
                        / part["median_area_dense"]
                    ).median()
                ),
            },
        )
    return pd.DataFrame(rows)


def stage_summary(benchmarks: pd.DataFrame) -> pd.DataFrame:
    """Per-stage latency (median, p95, p99), total time, and bytes."""
    frame = benchmarks.copy()
    grouped = frame.groupby(["stage", "condition_id"])
    out = grouped.agg(
        calls=("wall_s", "size"),
        total_wall_s=("wall_s", "sum"),
        total_cpu_s=("cpu_s", "sum"),
        median_wall_s=("wall_s", "median"),
        p95_wall_s=("wall_s", lambda v: float(np.quantile(v, 0.95))),
        p99_wall_s=("wall_s", lambda v: float(np.quantile(v, 0.99))),
        bytes_in=("bytes_in", "sum"),
        bytes_out=("bytes_out", "sum"),
        peak_rss_mb=("peak_rss_mb", "max"),
    ).reset_index()
    out["cpu_to_wall"] = out["total_cpu_s"] / out["total_wall_s"].replace(0, np.nan)
    return out
