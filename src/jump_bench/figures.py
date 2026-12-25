"""Static figures for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DPI = 130
LOW_CORRELATION = 0.6  # heat map cells below this use white text
PIPELINE_COLORS = {"A_dense": "#1f77b4", "D_published": "#2ca02c"}
APR_COLORS = ["#ff7f0e", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def _save(fig: plt.Figure, path: Path) -> Path:
    """Save and close a figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def storage_figure(storage: pd.DataFrame, path: Path) -> Path:
    """Bytes per image by representation, overall."""
    overall = storage[storage["channel"] == "all"].copy()
    overall = overall[overall["representation"] != "dense_uint16"]
    overall = overall.sort_values("bytes_per_image", ascending=False)
    dense = storage[
        (storage["channel"] == "all") & (storage["representation"] == "dense_uint16")
    ]["bytes_per_image"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    colors = [
        "#999999" if r.startswith(("source", "lossless", "jpeg")) else "#ff7f0e"
        for r in overall["representation"]
    ]
    ax.barh(overall["representation"], overall["bytes_per_image"] / 1e6, color=colors)
    ax.axvline(
        dense / 1e6,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"dense uint16 ({dense / 1e6:.2f} MB)",
    )
    ax.set_xlabel("MB per channel image (mean over the plate)")
    ax.set_title("Storage per image by representation (JPEG is for viewing only)")
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    return _save(fig, path)


def storage_by_channel_figure(storage: pd.DataFrame, path: Path) -> Path:
    """Compression ratio versus lossless dense, per APR setting and channel."""
    subset = storage[
        storage["representation"].str.startswith("apr_tol")
        & (storage["channel"] != "all")
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    channels = sorted(subset["channel"].unique())
    width = 0.8 / max(subset["representation"].nunique(), 1)
    for index, (rep, group) in enumerate(subset.groupby("representation")):
        values = group.set_index("channel").reindex(channels)["ratio_vs_lossless_dense"]
        ax.bar(
            np.arange(len(channels)) + index * width,
            values,
            width=width,
            label=rep,
            color=APR_COLORS[index % len(APR_COLORS)],
        )
    ax.axhline(1.0, color="black", linewidth=1)
    ax.set_xticks(np.arange(len(channels)) + 0.4 - width / 2, channels)
    ax.set_ylabel("lossless dense bytes / APR bytes")
    ax.set_title("APR size advantage over the lossless compressed dense baseline")
    ax.legend(fontsize=8)
    return _save(fig, path)


def fidelity_figure(fidelity: pd.DataFrame, path: Path) -> Path:
    """Median reconstruction error and SSIM against tolerance, by channel."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for channel, channel_group in fidelity.groupby("channel"):
        group = channel_group.sort_values("tolerance")
        axes[0].plot(
            group["tolerance"], group["rmse_median"], marker="o", label=channel
        )
        axes[1].plot(
            group["tolerance"], 1 - group["ssim_median"], marker="o", label=channel
        )
        axes[2].plot(
            group["tolerance"],
            group["median_size_ratio_vs_dense"],
            marker="o",
            label=channel,
        )
    for ax, title in zip(
        axes,
        [
            "median RMSE (intensity units)",
            "1 - SSIM (median)",
            "APR bytes / dense bytes (median)",
        ],
        strict=True,
    ):
        ax.set_xscale("log")
        ax.set_xlabel("APR tolerance")
        ax.set_title(title, fontsize=9)
    axes[0].set_yscale("log")
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7)
    return _save(fig, path)


def particle_figure(levels: pd.DataFrame, path: Path) -> Path:
    """Share of image pixels represented by particles of each side length."""
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for index, (apr_id, apr_group) in enumerate(levels.groupby("apr_id")):
        group = apr_group.sort_values("side")
        ax.plot(
            group["side"],
            group["pixel_share"],
            marker="o",
            label=apr_id,
            color=APR_COLORS[index % len(APR_COLORS)],
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("particle side (pixels)")
    ax.set_ylabel("share of image pixels")
    ax.set_title("Represented area by particle size")
    ax.legend(fontsize=8)
    return _save(fig, path)


def agreement_heatmap(summary: pd.DataFrame, path: Path, group: str = "family") -> Path:
    """Median feature Pearson correlation by comparison and feature group."""
    subset = summary[summary["group"] == group]
    table = subset.pivot_table(
        index="value", columns="comparison", values="median_pearson"
    )
    fig, ax = plt.subplots(
        figsize=(1.3 * max(len(table.columns), 3) + 3, 0.45 * len(table) + 1.6)
    )
    image = ax.imshow(
        table.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=1, cmap="viridis"
    )
    ax.set_xticks(
        range(len(table.columns)),
        [
            c.replace("A_dense_subset", "A(sub)").replace("A_dense", "A")
            for c in table.columns
        ],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(range(len(table.index)), table.index, fontsize=8)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white" if value < LOW_CORRELATION else "black",
                    fontsize=7,
                )
    fig.colorbar(image, ax=ax, label="median Pearson across wells")
    ax.set_title(f"Feature agreement by {group}")
    return _save(fig, path)


def tradeoff_figure(decision: pd.DataFrame, path: Path) -> Path:
    """Compression versus biological fidelity for each APR condition."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for prefix, marker in (("B", "o"), ("C", "s")):
        part = decision[decision["condition"].str.startswith(prefix)].sort_values(
            "tolerance"
        )
        label = {"B": "B (A's masks)", "C": "C (own segmentation)"}[prefix]
        axes[0].plot(
            part["storage_ratio_vs_lossless_dense"],
            part["median_feature_pearson"],
            marker=marker,
            label=label,
        )
        axes[1].plot(
            part["storage_ratio_vs_lossless_dense"],
            part["percent_replicating"],
            marker=marker,
            label=label,
        )
        axes[2].plot(
            part["storage_ratio_vs_lossless_dense"],
            part["replicate_map"],
            marker=marker,
            label=label,
        )
        for _, row in part.iterrows():
            axes[0].annotate(
                str(row["tolerance"]),
                (row["storage_ratio_vs_lossless_dense"], row["median_feature_pearson"]),
                fontsize=7,
            )
    baseline = decision.iloc[0]
    axes[1].axhline(
        baseline["baseline_percent_replicating"],
        color="black",
        linestyle="--",
        linewidth=1,
        label="baseline A (same fields)",
    )
    axes[2].axhline(
        baseline["baseline_replicate_map"], color="black", linestyle="--", linewidth=1
    )
    for ax, title in zip(
        axes,
        ["median feature Pearson vs baseline", "percent replicating", "replicate mAP"],
        strict=True,
    ):
        ax.set_xlabel("size ratio vs lossless dense (higher = smaller)")
        ax.set_title(title, fontsize=9)
    axes[1].legend(fontsize=7)
    return _save(fig, path)


def replicate_figure(
    per_perturbation: pd.DataFrame, metrics: pd.DataFrame, path: Path
) -> Path:
    """Replicate correlations per perturbation for each pipeline (shared features)."""
    subset = per_perturbation[per_perturbation["feature_set"] == "baseline_selected"]
    pipelines = sorted(subset["pipeline"].unique())
    fig, ax = plt.subplots(figsize=(1.1 * len(pipelines) + 3, 4.0))
    data = [
        subset[subset["pipeline"] == p]["median_correlation"].to_numpy()
        for p in pipelines
    ]
    ax.boxplot(
        data,
        tick_labels=[
            p.replace("A_dense_subset", "A(sub)").replace("A_dense", "A")
            for p in pipelines
        ],
        showmeans=True,
    )
    for position, values in enumerate(data, start=1):
        ax.scatter(
            np.full(len(values), position)
            + np.random.default_rng(0).normal(0, 0.04, len(values)),
            values,
            s=8,
            alpha=0.6,
            color="gray",
        )
    thresholds = metrics[
        (metrics["feature_set"] == "baseline_selected")
        & (metrics["pipeline"] == "A_dense")
    ]["null_threshold"]
    if len(thresholds):
        ax.axhline(
            float(thresholds.iloc[0]),
            color="red",
            linestyle=":",
            label="95th percentile of null (A)",
        )
        ax.legend(fontsize=8)
    ax.set_ylabel("median replicate correlation")
    ax.set_title("Replicate consistency per replicated compound")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    return _save(fig, path)


def counts_figure(wells: pd.DataFrame, path: Path) -> Path:
    """Cells per well: CP-Anywhere versus the published CellProfiler profile."""
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ok = wells[["cells_cp_anywhere", "cells_published"]].dropna()
    ax.scatter(ok["cells_published"], ok["cells_cp_anywhere"], s=10, alpha=0.6)
    limit = float(max(ok.max())) * 1.05
    ax.plot([0, limit], [0, limit], color="black", linewidth=1)
    correlation = ok["cells_cp_anywhere"].corr(ok["cells_published"])
    ax.set_xlabel("published CellProfiler cells per well")
    ax.set_ylabel("CP-Anywhere cells per well (border objects left out)")
    ax.set_title(f"Cell counts per well (r = {correlation:.2f})")
    return _save(fig, path)


def stage_figure(stages: pd.DataFrame, path: Path) -> Path:
    """Where the time goes: total wall-clock seconds per stage."""
    top = stages.groupby("stage")["total_wall_s"].sum().sort_values(ascending=False)
    top = top[~top.index.str.startswith("source_read_bytes")].head(14)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(top.index, top / 3600)
    ax.invert_yaxis()
    ax.set_xlabel("worker hours (sum over all fields and conditions)")
    ax.set_title("Compute time by stage")
    return _save(fig, path)


def scaling_figure(scaling: pd.DataFrame, path: Path) -> Path:
    """Throughput versus worker count (median over repeats, range shown)."""
    grouped = scaling.groupby("workers")["fields_per_s"]
    medians = grouped.median()
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.errorbar(
        medians.index,
        medians,
        yerr=[medians - grouped.min(), grouped.max() - medians],
        marker="o",
        capsize=3,
    )
    ideal = medians.iloc[0] * medians.index / medians.index[0]
    ax.plot(medians.index, ideal, linestyle=":", color="gray", label="ideal scaling")
    ax.set_xlabel("worker processes")
    ax.set_ylabel("fields per second (baseline condition)")
    ax.set_title("Worker scaling")
    ax.legend()
    return _save(fig, path)


def storage_access_figure(storage: pd.DataFrame, path: Path) -> Path:
    """Read throughput by storage pattern and cache state."""
    reads = storage[storage["pattern"] != "ssd_staging_from_isilon"].copy()
    reads["label"] = reads["pattern"] + np.where(
        reads["cache"].isin(["cold", "warm"]), " (" + reads["cache"] + ")", ""
    )
    summary = reads.groupby("label")["mb_per_s"].agg(
        ["median", lambda v: v.quantile(0.05), lambda v: v.quantile(0.95)]
    )
    summary.columns = ["median", "p05", "p95"]
    summary = summary.sort_values("median")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(
        summary.index,
        summary["median"],
        xerr=[summary["median"] - summary["p05"], summary["p95"] - summary["median"]],
        capsize=2,
    )
    ax.set_xscale("log")
    ax.set_xlabel("read throughput (MB/s, median with 5-95th percentile)")
    ax.set_title("Reading one source TIFF by storage pattern")
    return _save(fig, path)


def image_size_figure(sizes: pd.DataFrame, path: Path) -> Path:
    """Seconds per stage versus crop side length."""
    median = sizes.groupby(["stage", "side_px"])["seconds"].median().reset_index()
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for stage, group in median.groupby("stage"):
        ax.plot(group["side_px"], group["seconds"], marker="o", label=stage)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("crop side (pixels)")
    ax.set_ylabel("seconds per field (median)")
    ax.set_title("Cost versus image size")
    ax.legend()
    return _save(fig, path)


def quality_shift_figure(shift: pd.DataFrame, path: Path) -> Path:
    """Median relative change of quality metrics after APR, by representation."""
    summary = (
        shift.groupby(["representation_id", "source"])["median_relative_change"]
        .median()
        .unstack()
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    summary.plot.bar(ax=ax)
    ax.set_yscale("log")
    ax.set_ylabel("median relative change vs dense")
    ax.set_title("Whole-image quality metrics after APR")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, path)


def umap_static_figure(embedding: pd.DataFrame, path: Path) -> Path:
    """Static UMAP: baseline by control type, then every pipeline in one space."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    base = embedding[embedding["pipeline"] == "A_dense"]
    kind = base["Metadata_control_type"].fillna("treatment")
    for name, group in base.groupby(kind):
        axes[0].scatter(group["umap1"], group["umap2"], s=12, label=name, alpha=0.8)
    axes[0].set_title("Baseline (A): control type", fontsize=9)
    axes[0].legend(fontsize=7)
    for name, group in embedding.groupby("pipeline"):
        axes[1].scatter(group["umap1"], group["umap2"], s=8, alpha=0.5, label=name)
    axes[1].set_title("All pipelines in the baseline-fitted space", fontsize=9)
    axes[1].legend(fontsize=6, ncol=2)
    for ax in axes:
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    return _save(fig, path)


def _tolerance(condition: str) -> int:
    """Tolerance from a condition id such as ``B_apr_tol064``."""
    return int(condition.rsplit("tol", maxsplit=1)[-1])


def morphem_cells_figure(cells: pd.DataFrame, path: Path) -> Path:
    """Cosine between matched cell embeddings (baseline against APR), per tolerance."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, prefix, title in (
        (axes[0], "B", "B: baseline nuclei on APR images"),
        (axes[1], "C", "C: nuclei found again on APR images"),
    ):
        part = cells[cells["condition"].str.startswith(prefix + "_")]
        everything = part[part["channel"] == "all"].copy()
        everything["tolerance"] = everything["condition"].map(_tolerance)
        everything = everything.sort_values("tolerance")
        x = np.arange(len(everything))
        ax.bar(
            x,
            everything["median_cosine"],
            color="#1f77b4",
            alpha=0.6,
            label="all channels",
        )
        ax.vlines(x, everything["p05_cosine"], everything["p95_cosine"], color="black")
        for name in sorted(set(part["channel"]) - {"all"}):
            sub = part[part["channel"] == name].copy()
            sub["tolerance"] = sub["condition"].map(_tolerance)
            sub = sub.sort_values("tolerance")
            ax.plot(x, sub["median_cosine"], marker="o", linestyle="", label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(everything["tolerance"].astype(str))
        ax.set_xlabel("APR tolerance")
        ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("median cosine of matched cells (bar), 5th-95th percentile")
    axes[0].set_ylim(min(0.0, float(cells["p05_cosine"].min()) - 0.05), 1.02)
    axes[1].legend(fontsize=7, ncol=2)
    return _save(fig, path)


def morphem_replicate_figure(metrics: pd.DataFrame, path: Path) -> Path:
    """Replicate metrics of MorphEm profiles: baseline subset against APR conditions."""
    conditions = sorted(
        (c for c in metrics["pipeline"] if c[:2] in {"B_", "C_"}),
        key=lambda c: (c[0], _tolerance(c)),
    )
    order = ["A_dense_subset", *conditions]
    frame = metrics.set_index("pipeline").loc[order].reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, column, title in (
        (axes[0], "median_replicate_correlation", "Median replicate correlation"),
        (axes[1], "percent_replicating", "Percent replicating"),
        (axes[2], "replicate_map", "Replicate mAP"),
    ):
        colors = [
            "#1f77b4"
            if n == "A_dense_subset"
            else "#ff7f0e"
            if n[0] == "B"
            else "#2ca02c"
            for n in frame["pipeline"]
        ]
        ax.bar(np.arange(len(frame)), frame[column], color=colors)
        ax.set_xticks(np.arange(len(frame)))
        ax.set_xticklabels(
            [
                n.replace("apr_tol", "").replace("A_dense_subset", "A")
                for n in frame["pipeline"]
            ],
            rotation=60,
            fontsize=7,
        )
        ax.set_title(title, fontsize=9)
    return _save(fig, path)


def build_figures(  # noqa: C901, PLR0912
    results: Path, benchmarks: Path, out_dir: Path
) -> dict[str, Path]:
    """Draw every figure whose inputs exist and return their paths."""

    def read(name: str, folder: Path = results) -> pd.DataFrame | None:
        path = folder / name
        return pd.read_csv(path) if path.exists() else None

    figures: dict[str, Path] = {}
    storage = read("storage.csv")
    fidelity = read("apr_fidelity_summary.csv")
    levels = read("apr_particle_levels.csv")
    agreement = read("agreement_summary.csv")
    decision = read("apr_decision.csv")
    per_perturbation = read("replicate_per_perturbation.csv")
    metrics = read("profile_metrics.csv")
    wells = read("well_summary.csv")
    stages = read("stage_summary.csv")
    shift = read("quality_shift.csv")
    embedding = read("umap_embedding.csv")
    if storage is not None:
        figures["storage"] = storage_figure(storage, out_dir / "storage.png")
        figures["storage_by_channel"] = storage_by_channel_figure(
            storage, out_dir / "storage_by_channel.png"
        )
    if fidelity is not None:
        figures["fidelity"] = fidelity_figure(fidelity, out_dir / "fidelity.png")
    if levels is not None and not levels.empty:
        figures["particles"] = particle_figure(levels, out_dir / "particles.png")
    if agreement is not None:
        figures["agreement_family"] = agreement_heatmap(
            agreement, out_dir / "agreement_family.png", "family"
        )
        figures["agreement_channel"] = agreement_heatmap(
            agreement, out_dir / "agreement_channel.png", "channel"
        )
    if decision is not None and not decision.empty:
        figures["tradeoff"] = tradeoff_figure(decision, out_dir / "tradeoff.png")
    if (
        per_perturbation is not None
        and metrics is not None
        and not per_perturbation.empty
    ):
        figures["replicates"] = replicate_figure(
            per_perturbation, metrics, out_dir / "replicates.png"
        )
    if wells is not None:
        figures["counts"] = counts_figure(wells, out_dir / "counts.png")
    if stages is not None:
        figures["stages"] = stage_figure(stages, out_dir / "stages.png")
    if shift is not None and not shift.empty:
        figures["quality_shift"] = quality_shift_figure(
            shift, out_dir / "quality_shift.png"
        )
    if embedding is not None:
        figures["umap"] = umap_static_figure(embedding, out_dir / "umap.png")
    morphem_cells = read("morphem_cell_agreement.csv")
    morphem_metrics = read("morphem_metrics.csv")
    morphem_embedding = read("morphem_umap_embedding.csv")
    if morphem_cells is not None and not morphem_cells.empty:
        figures["morphem_cells"] = morphem_cells_figure(
            morphem_cells, out_dir / "morphem_cells.png"
        )
    if morphem_metrics is not None and not morphem_metrics.empty:
        figures["morphem_replicates"] = morphem_replicate_figure(
            morphem_metrics, out_dir / "morphem_replicates.png"
        )
    if morphem_embedding is not None:
        figures["morphem_umap"] = umap_static_figure(
            morphem_embedding, out_dir / "morphem_umap.png"
        )
    for key, name, function in (
        ("scaling", "scaling.csv", scaling_figure),
        ("storage_access", "storage.csv", storage_access_figure),
        ("image_size", "image_size.csv", image_size_figure),
    ):
        frame = read(name, benchmarks)
        if frame is not None and not frame.empty:
            figures[key] = function(frame, out_dir / f"{key}.png")
    return figures
