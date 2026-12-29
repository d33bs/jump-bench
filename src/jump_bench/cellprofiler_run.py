"""Run the published JUMP CellProfiler pipeline in a container, one field at a time.

This is the "traditional CellProfiler" side of the timing comparison. The pipeline is
the one the JUMP consortium used for ``cpg0016-jump`` (``JUMP_analysis_v3.cppipe``).
CellProfiler runs inside an Apptainer (or Docker) image built from
``containers/cellprofiler.def``. Each field gets its own container run, which is how
the published per-site outputs were made, so every field has its own wall time, CPU
time, peak memory and per-module times.

Nothing here is tied to one plate: the CSV that tells CellProfiler where the images
are is rewritten for the chosen fields, and the images come from the data root.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from jump_bench import data

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

CELLPROFILER_VERSION = "4.2.8"
PIPELINE_NAME = "JUMP_analysis_v3.cppipe"
# imaging-platform-pipelines, the commit that last changed the file (2021-07-23).
# The repository declares no license, so the file is fetched at run time and is not
# copied into this repository.
PIPELINE_COMMIT = "3eb4ff5676aa7889666f09b606cd915c8b9ea839"
PIPELINE_URL = (
    "https://raw.githubusercontent.com/broadinstitute/imaging-platform-pipelines/"
    f"{PIPELINE_COMMIT}/JUMP_production/{PIPELINE_NAME}"
)
PIPELINE_SHA256 = "1f11201c7a46dcc730fcbb9f8a72e25337505de8151edc4d16bca3a88c4a8509"
BASE_URL = "https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump"
LOAD_DATA_NAME = "load_data.csv"
OUTPUT_TABLES = ("Cells", "Cytoplasm", "Experiment", "Image", "Nuclei")
OBJECT_TABLES = ("Nuclei", "Cells", "Cytoplasm")
MODULE_COLUMNS = ["image_number", "module_number", "module", "cpu_s", "wall_s"]
RELATIVE_TOLERANCE = 1e-4
_MODULE_TIME = re.compile(
    r"Image # (\d+), module (\w+) # (\d+): "
    r"CPU_time = ([\d.]+) secs, Wall_time = ([\d.]+) secs"
)
_LOAD_DATA_DIRECTORY = re.compile(r"^    Input data file location:.*$", re.MULTILINE)
_LOAD_DATA_NAME = re.compile(r"^    Name of the file:.*$", re.MULTILINE)
POLL_SECONDS = 0.2

Runtime = Literal["apptainer", "docker"]


def load_data_for_fields(
    frame: pd.DataFrame,
    fields: Sequence[tuple[str, int]],
    prefix: str,
    raw_dir: Path,
) -> pd.DataFrame:
    """Pick fields from a JUMP ``load_data`` table and point it at local files.

    Args:
        frame: The ``load_data_with_illum.csv`` table (S3 URLs).
        fields: ``(well, site)`` pairs, in the order to keep.
        prefix: Key prefix of the dataset in the bucket (``cpg0016-jump``).
        raw_dir: Local folder that mirrors the bucket below ``prefix``.

    Returns:
        The chosen rows, with every ``URL_*`` column rewritten to ``file://`` URLs.

    Raises:
        ValueError: A requested field is not in the table.
    """
    keyed = frame.set_index(["Metadata_Well", "Metadata_Site"], drop=False)
    missing = [f for f in fields if f not in keyed.index]
    if missing:
        raise ValueError(f"fields not in the load_data table: {missing}")
    chosen = keyed.loc[list(fields)].reset_index(drop=True)
    for column in chosen.columns:
        if column.startswith("URL_"):
            chosen[column] = [
                f"file://{data.source_key_to_local(url, prefix, raw_dir)}"
                for url in chosen[column]
            ]
    return chosen


def missing_inputs(frame: pd.DataFrame, prefix: str, raw_dir: Path) -> list[str]:
    """Return the keys (below ``prefix``) of input files that are not on disk yet."""
    del prefix  # the URLs are already local; the key is the path below raw_dir
    missing: dict[str, None] = {}
    for column in frame.columns:
        if not column.startswith("URL_"):
            continue
        for url in frame[column]:
            path = Path(url.removeprefix("file://"))
            if not path.exists():
                missing[str(path.relative_to(raw_dir))] = None
    return list(missing)


DOWNLOAD_TRIES = 5


def download_inputs(
    keys: Iterable[str],
    raw_dir: Path,
    base_url: str = BASE_URL,
    workers: int = 16,
) -> None:
    """Download keys from the public bucket into ``raw_dir``; keep existing files.

    Files are fetched ``workers`` at a time, because one file at a time takes about
    two hours for a whole plate. A failed file is tried again up to five times; the
    first file that still fails is raised once all are done.
    """

    def fetch(key: str) -> None:
        target = raw_dir / key
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(DOWNLOAD_TRIES):
            partial = target.with_name(f"{target.name}.part-{uuid.uuid4().hex}")
            try:
                with (
                    urllib.request.urlopen(
                        f"{base_url}/{key}", timeout=120
                    ) as response,
                    partial.open("wb") as handle,
                ):
                    shutil.copyfileobj(response, handle)
                partial.replace(target)
                return
            except OSError:
                if attempt == DOWNLOAD_TRIES - 1:
                    raise
                time.sleep(2**attempt)
            finally:
                partial.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(fetch, key) for key in keys]:
            future.result()


def sha256_or_none(path: Path) -> str | None:
    """SHA-256 of a file, or ``None`` when it is not a file (such as a Docker tag)."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_pipeline_text(path: Path, sha256: str = PIPELINE_SHA256) -> str:
    """Read the pipeline file after checking it is the pinned one."""
    body = path.read_bytes()
    actual = hashlib.sha256(body).hexdigest()
    if actual != sha256:
        raise ValueError(f"{path} has sha256 {actual}, expected {sha256}")
    return body.decode()


def fetch_pipeline(destination: Path) -> str:
    """Download the pinned JUMP pipeline once and return its text."""
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part-{uuid.uuid4().hex}")
        try:
            with (
                urllib.request.urlopen(PIPELINE_URL, timeout=120) as response,
                partial.open("wb") as handle,
            ):
                shutil.copyfileobj(response, handle)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)
    return verified_pipeline_text(destination)


def patch_pipeline(text: str, data_dir: Path, csv_name: str) -> str:
    """Point the LoadData module at ``data_dir / csv_name``.

    Raises:
        ValueError: The pipeline has no LoadData file settings (it changed).
    """
    text, directory_hits = _LOAD_DATA_DIRECTORY.subn(
        lambda _: f"    Input data file location:Elsewhere...|{data_dir}", text, count=1
    )
    if not directory_hits:
        raise ValueError("pipeline has no 'Input data file location' setting")
    text, name_hits = _LOAD_DATA_NAME.subn(
        lambda _: f"    Name of the file:{csv_name}", text, count=1
    )
    if not name_hits:
        raise ValueError("pipeline has no 'Name of the file' setting")
    return text


def container_command(
    image: Path | str,
    pipeline: Path,
    input_dir: Path,
    output_dir: Path,
    *,
    read_only: Iterable[Path] = (),
    runtime: Runtime = "apptainer",
) -> list[str]:
    """Build the headless CellProfiler command for one field.

    One thread per math library so a field uses one core, which keeps CPU time
    comparable between fields and with other tools.
    """
    arguments = [
        "--run",
        "--run-headless",
        "-p",
        str(pipeline),
        "-i",
        str(input_dir),
        "-o",
        str(output_dir),
    ]
    writable = [input_dir, output_dir, pipeline.parent]
    if runtime == "apptainer":
        command = ["apptainer", "run", "--cleanenv", "--env", "OMP_NUM_THREADS=1"]
        for path in writable:
            command += ["--bind", f"{path}:{path}"]
        for path in read_only:
            command += ["--bind", f"{path}:{path}:ro"]
        return [*command, str(image), *arguments]
    command = [
        "docker",
        "run",
        "--rm",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "OMP_NUM_THREADS=1",
    ]
    for path in writable:
        command += ["-v", f"{path}:{path}"]
    for path in read_only:
        command += ["-v", f"{path}:{path}:ro"]
    return [*command, str(image), *arguments]


def parse_module_times(text: str) -> pd.DataFrame:
    """Read the per-module CPU and wall times CellProfiler prints after a run."""
    rows = [
        (int(image), int(number), name, float(cpu), float(wall))
        for image, name, number, cpu, wall in _MODULE_TIME.findall(text)
    ]
    return pd.DataFrame(rows, columns=pd.Index(MODULE_COLUMNS))


def spread_wells(wells: Iterable[str], count: int) -> list[str]:
    """Pick ``count`` wells evenly spaced through the sorted wells."""
    ordered = sorted(set(wells))
    if len(ordered) <= count:
        return ordered
    step = len(ordered) / count
    return [ordered[int((i + 0.5) * step)] for i in range(count)]


def compare_object_tables(
    ours: pd.DataFrame, theirs: pd.DataFrame, name: str
) -> dict[str, Any]:
    """Count objects and identical columns between two per-object CellProfiler tables.

    Values are compared one by one only when both tables have the same number of
    objects, in the same order (CellProfiler writes them by object number).
    """
    shared = [
        c
        for c in ours.columns
        if c in theirs.columns
        and pd.api.types.is_numeric_dtype(ours[c])
        and pd.api.types.is_numeric_dtype(theirs[c])
    ]
    identical = 0
    if len(ours) == len(theirs):
        for column in shared:
            identical += int(
                np.isclose(
                    ours[column].to_numpy(float),
                    theirs[column].to_numpy(float),
                    rtol=RELATIVE_TOLERANCE,
                    atol=1e-9,
                    equal_nan=True,
                ).all()
            )
    return {
        "table": name,
        "objects_ours": len(ours),
        "objects_published": len(theirs),
        "columns_compared": len(shared),
        "columns_identical": identical,
        "only_ours": len(set(ours.columns) - set(theirs.columns)),
        "only_published": len(set(theirs.columns) - set(ours.columns)),
    }


def field_is_done(field_dir: Path) -> bool:
    """A field is done when its run exited 0 and every output table exists."""
    result = field_dir / "result.json"
    if not result.exists():
        return False
    if json.loads(result.read_text()).get("returncode") != 0:
        return False
    return all((field_dir / "out" / f"{name}.csv").exists() for name in OUTPUT_TABLES)


def set_aside_previous(field_dir: Path) -> None:
    """Rename an earlier attempt's output and log beside it, never deleting them."""
    out = field_dir / "out"
    if not (out.is_dir() and any(out.iterdir())):
        return
    previous = field_dir / f"out.previous-{uuid.uuid4().hex}"
    out.rename(previous)
    log = field_dir / "cellprofiler.log"
    if log.exists():
        log.rename(field_dir / f"{previous.name}.cellprofiler.log")
    for stale in ("result.json", "module_times.csv"):
        (field_dir / stale).unlink(missing_ok=True)
    out.mkdir()


def prepare_field(
    field_dir: Path, load_data: pd.DataFrame, pipeline_text: str
) -> tuple[Path, Path]:
    """Write a field's CSV and patched pipeline; return ``(input dir, pipeline)``."""
    in_dir = field_dir / "in"
    in_dir.mkdir(parents=True, exist_ok=True)
    (field_dir / "out").mkdir(exist_ok=True)
    load_data.to_csv(in_dir / LOAD_DATA_NAME, index=False)
    pipeline = field_dir / "pipeline.cppipe"
    pipeline.write_text(patch_pipeline(pipeline_text, in_dir, LOAD_DATA_NAME))
    return in_dir, pipeline


def _wait_for(pid: int, timeout: float) -> tuple[int, Any, bool]:
    """Wait for a child, killing it after ``timeout`` seconds.

    Returns ``(exit code, resource usage of the child, timed out)``. Uses ``wait4``
    so the usage belongs to this child alone, even when other fields run beside it.
    """
    deadline = time.monotonic() + timeout
    timed_out = False
    while True:
        done, status, usage = os.wait4(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status), usage, timed_out
        if not timed_out and time.monotonic() > deadline:
            timed_out = True
            os.kill(pid, 9)
        time.sleep(POLL_SECONDS)


def run_field(
    field_dir: Path, command: Sequence[str], timeout: float
) -> dict[str, Any]:
    """Run one field's container command and record how long it took.

    Writes ``command.txt``, ``cellprofiler.log`` (stdout and stderr),
    ``module_times.csv`` and ``result.json`` into ``field_dir``. Peak memory is
    given in bytes on both Linux and macOS.
    """
    log_path = field_dir / "cellprofiler.log"
    # the command goes in its own file so the log holds only what CellProfiler printed
    (field_dir / "command.txt").write_text(" ".join(command) + "\n")
    started = time.perf_counter()
    with log_path.open("w") as log:
        process = subprocess.Popen(list(command), stdout=log, stderr=subprocess.STDOUT)
        returncode, usage, timed_out = _wait_for(process.pid, timeout)
        process.returncode = returncode
    wall = time.perf_counter() - started
    modules = parse_module_times(log_path.read_text())
    modules.to_csv(field_dir / "module_times.csv", index=False)
    rss_unit = 1 if sys.platform == "darwin" else 1024
    result = {
        "returncode": returncode,
        "timed_out": timed_out,
        "wall_s": wall,
        "cpu_s": usage.ru_utime + usage.ru_stime,
        "max_rss_bytes": usage.ru_maxrss * rss_unit,
        "module_wall_s": round(float(modules["wall_s"].to_numpy(float).sum()), 6),
        "module_cpu_s": round(float(modules["cpu_s"].to_numpy(float).sum()), 6),
    }
    (field_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def run_fields(
    run_dir: Path,
    fields: Sequence[tuple[str, int]],
    load_data: pd.DataFrame,
    prefix: str,
    raw_dir: Path,
    pipeline_text: str,
    build_command: Callable[[Path, Path, Path], list[str]],
    *,
    workers: int,
    timeout: float,
) -> pd.DataFrame:
    """Run every field through CellProfiler, ``workers`` containers at a time.

    Fields that already finished are skipped, so a stopped run can be started again.
    A field whose earlier attempt did not finish has that attempt set aside first.

    Args:
        run_dir: Folder of this run; each field gets ``fields/<image_id>`` below it.
        fields: ``(well, site)`` pairs.
        load_data: The full ``load_data_with_illum.csv`` table (S3 URLs).
        prefix: Key prefix of the dataset in the bucket.
        raw_dir: Local folder that mirrors the bucket below ``prefix``.
        pipeline_text: The (unpatched) pipeline.
        build_command: Called with ``(input dir, pipeline path, output dir)``.
        workers: Containers to run at once.
        timeout: Seconds before a field is killed.

    Returns:
        One row per field with its returncode, times and whether it was skipped.
    """
    plate = str(load_data["Metadata_Plate"].iloc[0])

    def one(field: tuple[str, int]) -> dict[str, Any]:
        well, site = field
        image_id = data.image_id_for(plate, well, site)
        field_dir = run_dir / "fields" / image_id
        if field_is_done(field_dir):
            result = json.loads((field_dir / "result.json").read_text())
            return {"image_id": image_id, "skipped": True, **result}
        field_dir.mkdir(parents=True, exist_ok=True)
        set_aside_previous(field_dir)
        table = load_data_for_fields(load_data, [field], prefix, raw_dir)
        in_dir, pipeline = prepare_field(field_dir, table, pipeline_text)
        command = build_command(in_dir, pipeline, field_dir / "out")
        result = run_field(field_dir, command, timeout)
        return {"image_id": image_id, "skipped": False, **result}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, fields))
    return pd.DataFrame(rows)


def summarize_run(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write ``fields.csv`` and ``modules.csv`` for the fields that finished.

    Returns:
        ``(per-field table, per-module table)``. The module table gives, for each
        module, the number of fields and the total and median CPU and wall seconds.
    """
    field_rows = []
    module_frames = []
    for result_path in sorted((run_dir / "fields").glob("*/result.json")):
        result = json.loads(result_path.read_text())
        if result.get("returncode") != 0:
            continue
        image_id = result_path.parent.name
        field_rows.append({"image_id": image_id, **result})
        modules = pd.read_csv(result_path.parent / "module_times.csv")
        module_frames.append(modules.assign(image_id=image_id))
    fields = pd.DataFrame(field_rows)
    modules = pd.concat(module_frames, ignore_index=True)
    summary = (
        modules.groupby(["module_number", "module"])
        .agg(
            fields=("image_id", "nunique"),
            total_cpu_s=("cpu_s", "sum"),
            total_wall_s=("wall_s", "sum"),
            median_cpu_s=("cpu_s", "median"),
            median_wall_s=("wall_s", "median"),
        )
        .reset_index()
    )
    fields.to_csv(run_dir / "fields.csv", index=False)
    summary.to_csv(run_dir / "modules.csv", index=False)
    return fields, summary


def compare_with_published(
    run_dir: Path,
    plate: str,
    analysis_prefix: str,
    base_url: str = BASE_URL,
) -> pd.DataFrame:
    """Compare each field's outputs with the consortium's published per-site outputs.

    Args:
        run_dir: Folder of this run.
        plate: Plate name.
        analysis_prefix: Key (below ``base_url``) of the plate's ``analysis`` folder.
        base_url: Where the keys are read from.

    Returns:
        One row per field and object table (also written to
        ``published_agreement.csv``).
    """
    rows = []
    for out in sorted((run_dir / "fields").glob("*/out")):
        image_id = out.parent.name
        _, well, site = image_id.split("__")
        site_name = f"{plate}-{well}-{int(site.removeprefix('s'))}"
        for name in OBJECT_TABLES:
            if not (out / f"{name}.csv").exists():
                continue
            url = f"{base_url}/{analysis_prefix}/{site_name}/{name}.csv"
            with urllib.request.urlopen(url, timeout=120) as response:
                theirs = pd.read_csv(BytesIO(response.read()))
            ours = pd.read_csv(out / f"{name}.csv")
            rows.append(
                {"image_id": image_id, **compare_object_tables(ours, theirs, name)}
            )
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "published_agreement.csv", index=False)
    return table


def choose_fields(
    table: pd.DataFrame,
    wells: str | Sequence[str] | None,
    n_wells: int,
    sites: str | int | Sequence[int] | None,
) -> list[tuple[str, int]]:
    """Turn command line choices into ``(well, site)`` pairs.

    ``wells`` may be a comma-separated string or a list; without it, ``n_wells``
    wells are spread over the plate. Without ``sites``, every site the table has for
    a well is used, so a field missing from the plate is left out. Sites given by
    name are kept as they are, so a missing one fails when the table is read.
    """
    if wells:
        chosen = wells.split(",") if isinstance(wells, str) else list(wells)
    else:
        chosen = spread_wells(table["Metadata_Well"], n_wells)
    if sites is None:
        present = table.groupby("Metadata_Well")["Metadata_Site"].apply(
            lambda s: sorted(int(x) for x in s)
        )
        return [(w, s) for w in chosen for s in present.get(w, [])]
    if isinstance(sites, str):
        site_list = [int(x) for x in sites.split(",")]
    elif isinstance(sites, int):
        site_list = [sites]
    else:
        site_list = [int(x) for x in sites]
    return [(w, s) for w in chosen for s in site_list]


def write_run_record(run_dir: Path, record: dict[str, object]) -> None:
    """Write ``run.json`` (what was run, with which image, pipeline and machine)."""
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, default=str))


ANYWHERE_STAGES = (
    "source_read",
    "illumination_correction",
    "quality_assessment",
    "segmentation",
    "feature_extraction",
)
ANYWHERE_CONDITIONS = ("dense", "A_dense")


def cp_anywhere_times(
    warehouse: Path, image_ids: Iterable[str], runs: str = "main_*"
) -> pd.DataFrame:
    """Per-field cost of cp-anywhere's baseline run, from its warehouse records.

    Counts the stages that do CellProfiler's work (read, illumination correction,
    image quality, segmentation, features) for the dense image only. Sub-stages of
    feature extraction are left out because the parent stage already includes them.

    Returns:
        One row per field found: ``image_id``, ``wall_s`` and ``cpu_s`` (sums over
        the stages above). Fields without a record in a run matching ``runs`` are
        left out.
    """
    rows = []
    for image_id in image_ids:
        records = sorted(warehouse.glob(f"runs/{runs}/done/{image_id}.json"))
        if not records:
            continue
        benchmarks = json.loads(records[0].read_text())["tables"]["benchmarks"]
        kept = [
            b
            for b in benchmarks
            if b["stage"] in ANYWHERE_STAGES
            and b["condition_id"] in ANYWHERE_CONDITIONS
        ]
        rows.append(
            {
                "image_id": image_id,
                "wall_s": sum(b["wall_s"] for b in kept),
                "cpu_s": sum(b["cpu_s"] for b in kept),
            }
        )
    return pd.DataFrame(rows, columns=pd.Index(["image_id", "wall_s", "cpu_s"]))


def timing_comparison(
    cellprofiler: pd.DataFrame, cp_anywhere: pd.DataFrame
) -> pd.DataFrame:
    """Join both tools' per-field times and give CellProfiler-to-cp-anywhere ratios."""
    table = cellprofiler[["image_id", "wall_s", "cpu_s"]].merge(
        cp_anywhere[["image_id", "wall_s", "cpu_s"]],
        on="image_id",
        suffixes=("_cellprofiler", "_cp_anywhere"),
    )
    table = table.rename(
        columns={
            "wall_s_cellprofiler": "cellprofiler_wall_s",
            "cpu_s_cellprofiler": "cellprofiler_cpu_s",
            "wall_s_cp_anywhere": "cp_anywhere_wall_s",
            "cpu_s_cp_anywhere": "cp_anywhere_cpu_s",
        }
    )
    table["wall_ratio"] = table["cellprofiler_wall_s"] / table["cp_anywhere_wall_s"]
    table["cpu_ratio"] = table["cellprofiler_cpu_s"] / table["cp_anywhere_cpu_s"]
    return table
