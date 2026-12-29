"""Traditional CellProfiler run through a container: inputs, commands and outputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from jump_bench import cellprofiler_run as cpr

PREFIX = "cpg0016-jump"
BUCKET = f"s3://cellpainting-gallery/{PREFIX}"
IMG = "source_4/images/Batch/images/MEAS/Images"
ILLUM = "source_4/images/Batch/illum/PLATE1"

# Lines in the format of a real CellProfiler 4.2.8 run (stderr of the container).
_STAMP = "Thu Dec 24 12:29:38 2026"
REAL_LOG = "\n".join(
    [
        "INFO:    fuse2fs not found, will not be able to mount EXT3 filesystems",
        "Experiment-wide values for mean threshold, etc calculated by "
        "MeasureImageQuality may be incorrect if the run is split into subsets.",
        "Times reported are CPU and Wall-clock times for each module",
        f"{_STAMP}: Image # 1, module LoadData # 1: "
        "CPU_time = 5.63 secs, Wall_time = 2.51 secs",
        f"{_STAMP}: Image # 1, module MeasureImageQuality # 3: "
        "CPU_time = 8.33 secs, Wall_time = 8.35 secs",
        f"{_STAMP}: Image # 1, module MeasureColocalization # 12: "
        "CPU_time = 27.04 secs, Wall_time = 27.03 secs",
        f"{_STAMP}: Image # 1, module ExportToSpreadsheet # 39: "
        "CPU_time = 0.00 secs, Wall_time = 0.00 secs",
        "\tUser time (seconds): 128.71",
        "",
    ]
)

# The two lines of the real JUMP_analysis_v3.cppipe that point LoadData at its CSV.
PIPELINE = (
    "LoadData:[module_num:1|svn_version:'Unknown']\n"
    "    Input data file location:Default Input Folder|Desktop\\\\load_data_csv"
    "\\\\2021_03_30_Horizon\\\\BR00121482\n"
    "    Name of the file:load_data_with_illum.csv\n"
    "    Load images based on this data?:Yes\n"
    "CorrectIlluminationApply:[module_num:2]\n"
)


def _load_data() -> pd.DataFrame:
    rows = []
    for well in ("A01", "A02"):
        for site in (1, 2):
            rows.append(
                {
                    "URL_IllumDNA": f"{BUCKET}/{ILLUM}/PLATE1_IllumDNA.npy",
                    "URL_OrigDNA": f"{BUCKET}/{IMG}/r01c0{site}f01p01-ch5.tiff",
                    "URL_OrigBrightfield": f"{BUCKET}/{IMG}/r01c0{site}f01p01-ch8.tiff",
                    "Metadata_Plate": "PLATE1",
                    "Metadata_Well": well,
                    "Metadata_Site": site,
                }
            )
    return pd.DataFrame(rows)


def test_fields_are_selected_and_urls_point_at_local_files(tmp_path: Path) -> None:
    table = cpr.load_data_for_fields(
        _load_data(), [("A02", 1), ("A01", 2)], PREFIX, tmp_path
    )
    assert list(zip(table["Metadata_Well"], table["Metadata_Site"], strict=True)) == [
        ("A02", 1),
        ("A01", 2),
    ]
    assert table["URL_OrigDNA"].iloc[0] == (
        f"file://{tmp_path}/{IMG}/r01c01f01p01-ch5.tiff"
    )
    assert table["URL_IllumDNA"].iloc[0].startswith(f"file://{tmp_path}/")
    assert table["Metadata_Plate"].tolist() == ["PLATE1", "PLATE1"]


def test_unknown_field_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="B07"):
        cpr.load_data_for_fields(_load_data(), [("B07", 1)], PREFIX, tmp_path)


def test_missing_inputs_lists_the_files_to_download(tmp_path: Path) -> None:
    table = cpr.load_data_for_fields(_load_data(), [("A01", 1)], PREFIX, tmp_path)
    present = tmp_path / ILLUM / "PLATE1_IllumDNA.npy"
    present.parent.mkdir(parents=True)
    present.write_bytes(b"x")
    missing = cpr.missing_inputs(table, PREFIX, tmp_path)
    assert missing == [
        f"{IMG}/r01c01f01p01-ch5.tiff",
        f"{IMG}/r01c01f01p01-ch8.tiff",
    ]


def test_download_writes_files_below_raw_and_skips_existing(tmp_path: Path) -> None:
    source = tmp_path / "bucket"
    (source / "a").mkdir(parents=True)
    (source / "a" / "one.tiff").write_bytes(b"one")
    raw = tmp_path / "raw"
    (raw / "a").mkdir(parents=True)
    (raw / "a" / "two.tiff").write_bytes(b"kept")
    cpr.download_inputs(["a/one.tiff", "a/two.tiff"], raw, base_url=f"file://{source}")
    assert (raw / "a" / "one.tiff").read_bytes() == b"one"
    assert (raw / "a" / "two.tiff").read_bytes() == b"kept"


def test_download_fetches_many_files_in_parallel_and_fails_on_a_missing_one(
    tmp_path: Path,
) -> None:
    source = tmp_path / "bucket"
    source.mkdir()
    keys = [f"d/{n}.tiff" for n in range(40)]
    (source / "d").mkdir()
    for key in keys:
        (source / key).write_bytes(key.encode())
    raw = tmp_path / "raw"
    cpr.download_inputs(keys, raw, base_url=f"file://{source}", workers=8)
    assert all((raw / key).read_bytes() == key.encode() for key in keys)
    with pytest.raises(OSError, match="gone"):
        cpr.download_inputs(
            ["d/gone.tiff"], raw, base_url=f"file://{source}", workers=8
        )
    assert not list(raw.rglob("*.part-*"))


def test_download_retries_a_transient_network_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "bucket"
    source.mkdir()
    (source / "one.tiff").write_bytes(b"one")
    real = cpr.urllib.request.urlopen
    calls = []

    def flaky(url: str, timeout: float) -> object:
        calls.append(url)
        if len(calls) == 1:
            raise TimeoutError("handshake timed out")
        return real(url, timeout=timeout)

    monkeypatch.setattr(cpr.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(cpr.time, "sleep", lambda _s: None)
    raw = tmp_path / "raw"
    cpr.download_inputs(["one.tiff"], raw, base_url=f"file://{source}", workers=1)
    assert (raw / "one.tiff").read_bytes() == b"one"
    assert len(calls) == 2


def test_download_gives_up_after_several_tries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always(url: str, timeout: float) -> object:
        raise TimeoutError("down")

    monkeypatch.setattr(cpr.urllib.request, "urlopen", always)
    monkeypatch.setattr(cpr.time, "sleep", lambda _s: None)
    with pytest.raises(TimeoutError):
        cpr.download_inputs(
            ["x.tiff"], tmp_path / "raw", base_url="file:///none", workers=1
        )


def test_pipeline_is_pointed_at_the_field_csv() -> None:
    text = cpr.patch_pipeline(PIPELINE, Path("/work/in"), "load_data.csv")
    assert "Input data file location:Elsewhere...|/work/in\n" in text
    assert "Name of the file:load_data.csv\n" in text
    assert "2021_03_30_Horizon" not in text
    assert text.count("\n") == PIPELINE.count("\n")


def test_pipeline_patch_fails_loudly_when_the_pipeline_changed() -> None:
    with pytest.raises(ValueError, match="Input data file location"):
        cpr.patch_pipeline("CorrectIlluminationApply:[module_num:2]\n", Path("/w"), "x")


def test_pipeline_is_checked_against_its_pinned_hash(tmp_path: Path) -> None:
    body = b"CellProfiler Pipeline\n"
    path = tmp_path / "p.cppipe"
    path.write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    assert cpr.verified_pipeline_text(path, digest) == body.decode()
    with pytest.raises(ValueError, match="sha256"):
        cpr.verified_pipeline_text(path, "0" * 64)


def test_apptainer_command_binds_inputs_read_only_and_cleans_the_environment() -> None:
    command = cpr.container_command(
        Path("/s/cp.sif"),
        Path("/w/field/pipeline.cppipe"),
        Path("/w/field/in"),
        Path("/w/field/out"),
        read_only=(Path("/data/raw"),),
    )
    assert command[:3] == ["apptainer", "run", "--cleanenv"]
    assert "/data/raw:/data/raw:ro" in command
    assert "/w/field/in:/w/field/in" in command
    assert "/w/field/out:/w/field/out" in command
    assert command[command.index("/s/cp.sif") + 1 :] == [
        "--run",
        "--run-headless",
        "-p",
        "/w/field/pipeline.cppipe",
        "-i",
        "/w/field/in",
        "-o",
        "/w/field/out",
    ]
    assert "OMP_NUM_THREADS=1" in command


def test_docker_command_uses_the_same_arguments() -> None:
    command = cpr.container_command(
        Path("cellprofiler/cellprofiler:4.2.8"),
        Path("/w/p.cppipe"),
        Path("/w/in"),
        Path("/w/out"),
        read_only=(Path("/data/raw"),),
        runtime="docker",
    )
    assert command[:3] == ["docker", "run", "--rm"]
    assert "/data/raw:/data/raw:ro" in command
    assert command[-2:] == ["-o", "/w/out"]


def test_module_times_are_read_from_the_cellprofiler_log() -> None:
    table = cpr.parse_module_times(REAL_LOG)
    assert table["module"].tolist() == [
        "LoadData",
        "MeasureImageQuality",
        "MeasureColocalization",
        "ExportToSpreadsheet",
    ]
    assert table["module_number"].tolist() == [1, 3, 12, 39]
    assert table["cpu_s"].tolist() == [5.63, 8.33, 27.04, 0.0]
    assert table["wall_s"].tolist() == [2.51, 8.35, 27.03, 0.0]
    assert set(table["image_number"]) == {1}


def test_log_without_module_times_gives_an_empty_table() -> None:
    table = cpr.parse_module_times("nothing here\n")
    assert table.empty
    assert list(table.columns) == [
        "image_number",
        "module_number",
        "module",
        "cpu_s",
        "wall_s",
    ]


def test_wells_are_spread_evenly_over_the_sorted_wells() -> None:
    wells = [f"A{n:02d}" for n in range(1, 21)]
    assert cpr.spread_wells(list(reversed(wells)), 4) == ["A03", "A08", "A13", "A18"]
    assert cpr.spread_wells(wells[:2], 4) == ["A01", "A02"]


def test_object_tables_agree_when_values_match() -> None:
    ours = pd.DataFrame({"ObjectNumber": [1, 2], "Area": [10.0, 20.0], "x": [1.0, 2.0]})
    theirs = pd.DataFrame(
        {"ObjectNumber": [1, 2], "Area": [10.0, 20.0001], "x": [1.0, 5.0]}
    )
    row = cpr.compare_object_tables(ours, theirs, "Nuclei")
    assert row["objects_ours"] == 2
    assert row["objects_published"] == 2
    assert row["columns_compared"] == 3
    assert row["columns_identical"] == 2  # Area within 1e-4 relative, x differs
    assert row["only_ours"] == 0
    assert row["only_published"] == 0


def test_object_tables_with_different_counts_are_not_compared_by_value() -> None:
    ours = pd.DataFrame({"Area": [1.0, 2.0]})
    theirs = pd.DataFrame({"Area": [1.0], "Extra": [3.0]})
    row = cpr.compare_object_tables(ours, theirs, "Cells")
    assert row["objects_ours"] == 2
    assert row["objects_published"] == 1
    assert row["columns_identical"] == 0
    assert row["only_published"] == 1


def test_a_field_with_all_outputs_is_done_and_one_without_is_not(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    assert not cpr.field_is_done(tmp_path)
    for name in cpr.OUTPUT_TABLES:
        (out / f"{name}.csv").write_text("a\n1\n")
    (tmp_path / "result.json").write_text('{"returncode": 0}')
    assert cpr.field_is_done(tmp_path)
    (out / "Cells.csv").unlink()
    assert not cpr.field_is_done(tmp_path)


def test_finished_attempt_is_set_aside_not_deleted(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "Cells.csv").write_text("old")
    (tmp_path / "cellprofiler.log").write_text("old log")
    cpr.set_aside_previous(tmp_path)
    assert not any(out.iterdir())
    (previous,) = [p for p in tmp_path.glob("out.previous-*") if p.is_dir()]
    assert (previous / "Cells.csv").read_text() == "old"
    assert any(p.name.endswith(".cellprofiler.log") for p in tmp_path.iterdir())


# The next test runs the real container. It needs Linux with Apptainer and the image
# built by scripts/cellprofiler_env.sh, so it is skipped elsewhere (including macOS).
def _real_container() -> tuple[str, Path] | None:
    sif = Path.home() / "jump-bench-scratch" / "cellprofiler.sif"
    exe = shutil.which("apptainer")
    if sys.platform != "linux" or exe is None or not sif.exists():
        return None
    return exe, sif


@pytest.mark.skipif(_real_container() is None, reason="needs Linux, apptainer, .sif")
def test_container_reports_the_pinned_cellprofiler_version() -> None:
    found = _real_container()
    assert found is not None
    exe, sif = found
    result = subprocess.run(
        [exe, "run", "--cleanenv", str(sif), "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip().splitlines()[-1] == cpr.CELLPROFILER_VERSION


STUB = (
    "import pathlib, sys; out = pathlib.Path(sys.argv[1]); "
    "[(out / f'{n}.csv').write_text('a\\n1\\n') for n in "
    "('Cells', 'Cytoplasm', 'Experiment', 'Image', 'Nuclei')]; "
    "print('Thu Dec 24 12:29:38 2026: Image # 1, module LoadData # 1: "
    "CPU_time = 1.50 secs, Wall_time = 0.75 secs', file=sys.stderr)"
)


def test_a_field_is_staged_with_its_csv_and_patched_pipeline(tmp_path: Path) -> None:
    table = cpr.load_data_for_fields(_load_data(), [("A01", 1)], PREFIX, tmp_path)
    field = tmp_path / "field"
    in_dir, pipeline = cpr.prepare_field(field, table, PIPELINE)
    assert in_dir == field / "in"
    assert pd.read_csv(in_dir / cpr.LOAD_DATA_NAME)["Metadata_Well"].tolist() == ["A01"]
    assert f"Elsewhere...|{in_dir}" in pipeline.read_text()
    assert (field / "out").is_dir()


def test_running_a_field_records_time_cpu_and_module_times(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    command = [sys.executable, "-c", STUB, str(tmp_path / "out")]
    result = cpr.run_field(tmp_path, command, timeout=60)
    assert result["returncode"] == 0
    assert result["wall_s"] > 0
    assert result["cpu_s"] >= 0
    assert result["max_rss_bytes"] > 0
    assert result["module_wall_s"] == 0.75
    assert cpr.field_is_done(tmp_path)
    assert (tmp_path / "module_times.csv").exists()
    assert "Image # 1" in (tmp_path / "cellprofiler.log").read_text()


def test_a_failing_field_is_recorded_and_not_done(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    command = [sys.executable, "-c", "import sys; sys.exit(3)"]
    result = cpr.run_field(tmp_path, command, timeout=60)
    assert result["returncode"] == 3
    assert not cpr.field_is_done(tmp_path)


def test_a_field_that_runs_too_long_is_killed_and_recorded(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    result = cpr.run_field(tmp_path, command, timeout=1)
    assert result["returncode"] != 0
    assert result["timed_out"] is True
    assert not cpr.field_is_done(tmp_path)


def _stub_builder(in_dir: Path, pipeline: Path, out_dir: Path) -> list[str]:
    assert (in_dir / cpr.LOAD_DATA_NAME).exists()
    assert pipeline.exists()
    return [sys.executable, "-c", STUB, str(out_dir)]


def test_fields_run_in_parallel_and_finished_ones_are_skipped(tmp_path: Path) -> None:
    fields = [("A01", 1), ("A02", 2)]
    run_dir = tmp_path / "run"

    def run() -> pd.DataFrame:
        return cpr.run_fields(
            run_dir,
            fields,
            _load_data(),
            PREFIX,
            tmp_path / "raw",
            PIPELINE,
            _stub_builder,
            workers=2,
            timeout=60,
        )

    first = run()
    assert first["image_id"].tolist() == ["PLATE1__A01__s01", "PLATE1__A02__s02"]
    assert first["returncode"].tolist() == [0, 0]
    assert first["skipped"].tolist() == [False, False]
    second = run()
    assert second["skipped"].tolist() == [True, True]
    assert second["wall_s"].tolist() == first["wall_s"].tolist()


def test_run_summary_has_one_row_per_field_and_per_module(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    cpr.run_fields(
        run_dir,
        [("A01", 1), ("A02", 2)],
        _load_data(),
        PREFIX,
        tmp_path / "raw",
        PIPELINE,
        _stub_builder,
        workers=1,
        timeout=60,
    )
    fields, modules = cpr.summarize_run(run_dir)
    assert len(fields) == 2
    assert {"image_id", "wall_s", "cpu_s", "max_rss_bytes"} <= set(fields.columns)
    row = modules.set_index("module").loc["LoadData"]
    assert row["fields"] == 2
    assert row["total_wall_s"] == 1.5
    assert row["median_cpu_s"] == 1.5
    assert (run_dir / "fields.csv").exists()
    assert (run_dir / "modules.csv").exists()


def test_outputs_are_compared_with_the_published_site_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    field = run_dir / "fields" / "PLATE1__A01__s01" / "out"
    field.mkdir(parents=True)
    published = tmp_path / "bucket" / "analysis" / "PLATE1-A01-1"
    published.mkdir(parents=True)
    for name in cpr.OBJECT_TABLES:
        frame = pd.DataFrame({"ObjectNumber": [1, 2], "Area": [10.0, 20.0]})
        frame.to_csv(field / f"{name}.csv", index=False)
        frame.to_csv(published / f"{name}.csv", index=False)
    table = cpr.compare_with_published(
        run_dir, "PLATE1", "analysis", base_url=f"file://{tmp_path / 'bucket'}"
    )
    assert table["table"].tolist() == list(cpr.OBJECT_TABLES)
    assert table["image_id"].unique().tolist() == ["PLATE1__A01__s01"]
    assert (table["objects_ours"] == table["objects_published"]).all()
    assert (table["columns_identical"] == table["columns_compared"]).all()
    assert (run_dir / "published_agreement.csv").exists()


def test_image_hash_is_none_for_a_tag_and_a_digest_for_a_file(tmp_path: Path) -> None:
    assert cpr.sha256_or_none(Path("cellprofiler/cellprofiler:4.2.8")) is None
    path = tmp_path / "x.sif"
    path.write_bytes(b"abc")
    assert cpr.sha256_or_none(path) == hashlib.sha256(b"abc").hexdigest()


def _site_table(wells: int = 20, sites: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Metadata_Well": f"A{n:02d}", "Metadata_Site": site}
            for n in range(1, wells + 1)
            for site in range(1, sites + 1)
        ]
    )


def test_fields_come_from_wells_and_sites_in_any_form() -> None:
    table = _site_table()
    assert cpr.choose_fields(table, "A02,A01", 4, "1,3") == [
        ("A02", 1),
        ("A02", 3),
        ("A01", 1),
        ("A01", 3),
    ]
    assert cpr.choose_fields(table, ("A05",), 4, 2) == [("A05", 2)]
    spread = cpr.choose_fields(table, None, 2, None)
    assert spread == [
        ("A06", 1),
        ("A06", 2),
        ("A06", 3),
        ("A16", 1),
        ("A16", 2),
        ("A16", 3),
    ]


def test_default_sites_are_the_ones_the_plate_has() -> None:
    table = _site_table(wells=2).query(
        "not (Metadata_Well == 'A02' and Metadata_Site == 3)"
    )
    assert cpr.choose_fields(table, None, 2, None) == [
        ("A01", 1),
        ("A01", 2),
        ("A01", 3),
        ("A02", 1),
        ("A02", 2),
    ]
    # Sites that were asked for by name are kept, so a missing one fails later, loudly.
    assert ("A02", 3) in cpr.choose_fields(table, "A02", 2, "3")


def test_run_record_is_written_as_json(tmp_path: Path) -> None:
    cpr.write_run_record(
        tmp_path, {"run_id": "x", "fields": [("A01", 1)], "workers": 2}
    )
    record = json.loads((tmp_path / "run.json").read_text())
    assert record == {"run_id": "x", "fields": [["A01", 1]], "workers": 2}


def _done(warehouse: Path, run: str, image_id: str, rows: list[tuple]) -> None:
    folder = warehouse / "runs" / run / "done"
    folder.mkdir(parents=True, exist_ok=True)
    benchmarks = [
        {"stage": s, "condition_id": c, "wall_s": w, "cpu_s": u, "peak_rss_mb": 100.0}
        for s, c, w, u in rows
    ]
    payload = {"image_id": image_id, "tables": {"benchmarks": benchmarks}}
    (folder / f"{image_id}.json").write_text(json.dumps(payload))


def test_cp_anywhere_cost_counts_only_the_baseline_stages(tmp_path: Path) -> None:
    _done(
        tmp_path,
        "main_apr",
        "P__A01__s01",
        [
            ("source_read", "dense", 1.0, 0.5),
            ("quality_assessment", "dense", 4.0, 4.0),
            ("quality_assessment", "apr_tol256", 4.5, 4.5),  # another condition
            ("feature_extraction", "A_dense", 20.0, 19.0),
            ("features_texture", "A_dense", 5.0, 5.0),  # part of feature_extraction
            ("jpeg_encode", "dense", 2.0, 2.0),  # not CellProfiler work
        ],
    )
    table = cpr.cp_anywhere_times(tmp_path, ["P__A01__s01", "P__A01__s02"])
    assert table["image_id"].tolist() == ["P__A01__s01"]
    assert table["wall_s"].tolist() == [25.0]
    assert table["cpu_s"].tolist() == [23.5]


def test_timing_comparison_gives_the_cpu_ratio_per_field() -> None:
    ours = pd.DataFrame(
        {"image_id": ["a", "b"], "wall_s": [130.0, 140.0], "cpu_s": [120.0, 150.0]}
    )
    other = pd.DataFrame(
        {"image_id": ["a", "b"], "wall_s": [40.0, 50.0], "cpu_s": [30.0, 50.0]}
    )
    table = cpr.timing_comparison(ours, other)
    assert table["cpu_ratio"].tolist() == [4.0, 3.0]
    assert table["wall_ratio"].tolist() == [3.25, 2.8]
    assert {"cellprofiler_cpu_s", "cp_anywhere_cpu_s"} <= set(table.columns)


def test_cp_anywhere_runs_can_be_picked_by_name(tmp_path: Path) -> None:
    _done(tmp_path, "main_apr", "P__A01__s01", [("source_read", "dense", 1.0, 1.0)])
    _done(tmp_path, "iso_a", "P__A01__s01", [("source_read", "dense", 9.0, 9.0)])
    both = cpr.cp_anywhere_times(tmp_path, ["P__A01__s01"], runs="iso_*")
    assert both["wall_s"].tolist() == [9.0]
