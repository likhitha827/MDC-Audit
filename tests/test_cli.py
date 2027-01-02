"""Tests for the CLI version flag and installation diagnostics."""

import csv
import errno
import json
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from typer.testing import CliRunner

from mdc_audit import __version__, cli

runner = CliRunner()
REQUIRED_IMPORTS = ["pandas", "numpy", "soundfile", "librosa", "plotly", "streamlit"]


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_ingestion_run_report(tmp_path, suffix):
    clips = tmp_path / "clips"
    clips.mkdir()
    audio = clips / "café one.wav"
    sf.write(audio, np.zeros(16000), 8000)
    source = tmp_path / f"metadata.{suffix}"
    report = tmp_path / "audit.json"
    frame = pd.DataFrame({"file_name": [audio.name, "missing.wav"], "text": ["NA", "a b c"]})
    if suffix == "csv":
        frame.to_csv(source, index=False)
    else:
        frame.to_parquet(source, engine="pyarrow", index=False)
    before = source.read_bytes(), audio.read_bytes()
    result = runner.invoke(cli.app, ["run", "-m", str(source), "-a", str(clips), "-o", str(report)])
    assert result.exit_code == 0, result.output
    data = json.loads(report.read_text(encoding="utf8"))
    assert data["metadata"]["avg_sentence_words"] == 2
    assert data["audio"]["missing_on_disk_clips"] == 1
    assert data["audio"]["orphan_audio_files"] == 0
    assert data["audio"]["file_metrics"][0]["speaking_rate_wps"] == 0.5
    assert (source.read_bytes(), audio.read_bytes()) == before


@pytest.mark.parametrize("case, message", [
    ("engine", "pip install pyarrow"), ("corrupt", "Parquet"), ("embedded", "file_name"),
    ("csv", "CSV"),
])
def test_ingestion_run_error(tmp_path, monkeypatch, case, message):
    source = tmp_path / ("bad.csv" if case == "csv" else "bad.parquet")
    report = tmp_path / "audit.json"
    if case == "embedded":
        pd.DataFrame({"audio": [b"abc"]}).to_parquet(source, engine="pyarrow")
    else:
        source.write_bytes(b"file_name,text\nbroken")
    if case == "engine":
        def missing(*args, **kwargs):
            raise ImportError("engine unavailable")

        monkeypatch.setattr(pd, "read_parquet", missing)
    result = runner.invoke(cli.app, ["run", "-m", str(source), "-o", str(report)])
    assert result.exit_code == 1 and message in result.output
    assert not report.exists()


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_compat_exact_audio_names(tmp_path, suffix):
    names = ["ok.wav", " ok.wav"]
    for name in names:
        sf.write(tmp_path / name, np.zeros(8000), 8000)
    frame = pd.DataFrame({
        "file_name": names, "text": ["one", "one two three"],
        "gender": ["female", "male"], "accents": ["north", "south"],
    })
    source = tmp_path / f"metadata.{suffix}"
    if suffix == "csv":
        frame.to_csv(source, index=False)
    else:
        frame.to_parquet(source, engine="pyarrow", index=False)
    args = ["run", "-m", str(source), "-a", str(tmp_path), "--format", "json"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    audio = json.loads(result.stdout)["audio"]
    rates = {m["filename"]: m["speaking_rate_wps"] for m in audio["file_metrics"]}
    assert rates == {"ok.wav": 1.0, " ok.wav": 3.0}
    assert audio["missing_on_disk_clips"] == audio["orphan_audio_files"] == 0
    assert audio["gender_duration_hours"] == {"female": 0.000278, "male": 0.000278}
    assert audio["accent_duration_hours"] == {"north": 0.000278, "south": 0.000278}


def test_demo_reports_speaking_rate_for_all_clips(tmp_path):
    result = runner.invoke(cli.app, ["demo", "--out-dir", str(tmp_path)])

    assert result.exit_code == 0, result.output
    clip_count = len(pd.read_csv(tmp_path / "validated.tsv", sep="\t"))
    assert clip_count > 0
    assert f"- **Speaking-Rate Measured Clips:** {clip_count}" in result.stdout.splitlines()


def test_version_only_prints_package_version(monkeypatch):
    def unexpected_import(name):
        raise AssertionError(f"Unexpected dependency import: {name}")

    monkeypatch.setattr(cli, "import_module", unexpected_import)
    result = runner.invoke(cli.app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout == f"{__version__}\n"


def test_doctor_checks_all_imports(monkeypatch):
    checked = []

    def fake_import(name):
        checked.append(name)
        return ModuleType(name)

    monkeypatch.setattr(cli, "import_module", fake_import)
    result = runner.invoke(cli.app, ["doctor"])

    assert result.exit_code == 0
    assert checked == REQUIRED_IMPORTS
    assert result.stdout.splitlines() == [
        f"mdc-audit {__version__}",
        *(f"[OK] {name}" for name in REQUIRED_IMPORTS),
    ]


def test_doctor_reports_all_import_failures_and_returns_nonzero(monkeypatch):
    checked = []

    def fake_import(name):
        checked.append(name)
        if name == "pandas":
            raise ModuleNotFoundError("No module named 'pandas'")
        if name == "soundfile":
            raise OSError("Native audio library failed to load")
        return ModuleType(name)

    monkeypatch.setattr(cli, "import_module", fake_import)
    result = runner.invoke(cli.app, ["doctor"])

    assert result.exit_code == 1
    assert checked == REQUIRED_IMPORTS
    assert "[FAIL] pandas: ModuleNotFoundError" in result.output
    assert "[FAIL] soundfile: OSError" in result.output
    assert "[OK] streamlit" in result.stdout


def _patch_auditor(monkeypatch, *, meta_warnings=(), audio_warnings=()):
    fake = SimpleNamespace(
        load_metadata_tsv=lambda _path: object(),
        audit_metadata=lambda _df: SimpleNamespace(warnings=list(meta_warnings)),
        audit_audio_directory=lambda _path, **_kw: SimpleNamespace(warnings=list(audio_warnings)),
        generate_markdown_report=lambda **_kw: "# Report\n",
        generate_json_report=lambda **_kw: "{}\n",
        generate_csv_report=lambda **_kw: "",
        generate_dataset_card=lambda **_kw: "",
        generate_html_report=lambda **_kw: "<html></html>",
    )
    monkeypatch.setitem(__import__("sys").modules, "mdc_audit.auditor", fake)


def test_run_strict_exits_nonzero_on_metadata_warnings(monkeypatch, tmp_path):
    metadata = tmp_path / "validated.tsv"
    metadata.write_text("path\tsentence\n", encoding="utf-8")
    _patch_auditor(monkeypatch, meta_warnings=["High missing rate"])

    result = runner.invoke(cli.app, ["run", "--metadata", str(metadata), "--strict"])
    assert result.exit_code == 1
    assert "# Report" in result.stdout


def test_run_strict_exits_nonzero_on_audio_warnings(monkeypatch, tmp_path):
    audio_dir = tmp_path / "clips"
    audio_dir.mkdir()
    _patch_auditor(monkeypatch, audio_warnings=["Low SNR"])

    result = runner.invoke(cli.app, ["run", "--audio-dir", str(audio_dir), "--strict"])
    assert result.exit_code == 1


def test_run_strict_exits_zero_without_warnings(monkeypatch, tmp_path):
    metadata = tmp_path / "validated.tsv"
    metadata.write_text("path\tsentence\n", encoding="utf-8")
    _patch_auditor(monkeypatch)

    result = runner.invoke(cli.app, ["run", "--metadata", str(metadata), "--strict"])
    assert result.exit_code == 0


def test_run_quiet_suppresses_stdout_with_output(monkeypatch, tmp_path):
    metadata = tmp_path / "validated.tsv"
    metadata.write_text("path\tsentence\n", encoding="utf-8")
    out_file = tmp_path / "report.md"
    _patch_auditor(monkeypatch)

    result = runner.invoke(
        cli.app, ["run", "--metadata", str(metadata), "--output", str(out_file), "--quiet"]
    )
    assert result.exit_code == 0
    assert result.stdout == ""
    assert out_file.read_text(encoding="utf-8") == "# Report\n"


def test_run_output_writes_file_without_dumping_report_to_stdout(monkeypatch, tmp_path):
    metadata = tmp_path / "validated.tsv"
    metadata.write_text("path\tsentence\n", encoding="utf-8")
    out_file = tmp_path / "report.md"
    _patch_auditor(monkeypatch)

    result = runner.invoke(
        cli.app, ["run", "--metadata", str(metadata), "--output", str(out_file)]
    )
    assert result.exit_code == 0
    assert out_file.read_text(encoding="utf-8") == "# Report\n"
    assert f"Report written to {out_file}" in result.stdout
    assert "# Report" not in result.stdout


def test_run_quarantine_out_without_output_still_prints_report(monkeypatch, tmp_path):
    audio_dir = tmp_path / "clips"
    audio_dir.mkdir()
    quarantine_file = tmp_path / "quarantine.csv"
    _patch_auditor(monkeypatch)
    sys.modules["mdc_audit.auditor"].generate_quarantine_csv = lambda *_a, **_kw: (
        "filename,reasons\nclip.wav,clipped\n"
    )

    result = runner.invoke(
        cli.app,
        ["run", "--audio-dir", str(audio_dir), "--quarantine-out", str(quarantine_file)],
    )
    assert result.exit_code == 0, result.output
    assert "# Report" in result.stdout
    assert f"Quarantine list written to {quarantine_file}" in result.stdout
    assert quarantine_file.read_text(encoding="utf-8") == "filename,reasons\nclip.wav,clipped\n"


@pytest.fixture
def dataset(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    sf.write(clips / "ok.wav", np.full(8000, 0.25), 8000)
    sf.write(clips / "bad.wav", np.r_[np.zeros(4000), np.ones(4000)], 8000)
    source = tmp_path / "source.tsv"
    source.write_text("path\tsentence\nok.wav\tone\nbad.wav\ttwo words\n", encoding="utf-8")
    return source, clips, tmp_path / "clean.tsv"


def invoke_filter(dataset, *options):
    source, clips, output = dataset
    return runner.invoke(
        cli.app,
        ["filter", "-m", str(source), "-a", str(clips), "-o", str(output), *options],
    )


def read_rows(path, delimiter="\t"):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream, delimiter=delimiter))


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--exclude-clipped"], ["ok.wav"]),
        (["--max-silence", "0"], ["ok.wav"]),
        (["--min-snr", "0"], ["ok.wav"]),
        (["--min-wps", "2"], ["bad.wav"]),
        (["--max-wps", "1"], ["ok.wav"]),
        (["--min-wps", "3"], []),
    ],
)
def test_filter_options(dataset, args, expected):
    result = invoke_filter(dataset, *args)
    assert result.exit_code == 0, result.output
    header, *rows = read_rows(dataset[2])
    assert header == ["path", "sentence"]
    assert [row[0] for row in rows] == expected
    if not expected:
        assert "warning" in result.output.lower()


def test_filter_summary(dataset):
    result = invoke_filter(dataset, "--exclude-clipped", "--max-silence", "0.2")
    assert result.exit_code == 0
    for text in (
        "Total: 2",
        "Retained: 1",
        "Excluded: 1",
        "clipped: 1",
        "high_silence: 1",
        "overlap",
        str(dataset[2]),
    ):
        assert text in result.output


@pytest.mark.parametrize("suffix,delimiter", [(".tsv", "\t"), (".csv", ",")])
def test_filter_round_trip(dataset, suffix, delimiter):
    source, clips, output = dataset
    source = source.with_suffix(suffix)
    header = ["audio_file", "transcription", "id", "a", "b", "c", "d", "e"]
    row = ["ok.wav", 'caf\u00e9\t"quoted",\r\nnext\nline', "001", "NA", "NULL", "NaN", "", "1.2300"]
    rows = [header, row, ["bad.wav", *row[1:]], row]
    with source.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream, delimiter=delimiter).writerows(rows)
    originals = {p: p.read_bytes() for p in [source, *clips.iterdir()]}
    hf = source.parent / "metadata.csv"
    result = invoke_filter((source, clips, output), "--max-silence", "1", "--hf-output", str(hf))
    assert result.exit_code == 0, result.output
    assert read_rows(output) == rows
    assert read_rows(hf, ",") == [
        ["file_name", "text", *header[2:]],
        *[["clips/" + fields[0], *fields[1:]] for fields in rows[1:]],
    ]
    assert str(hf) in result.output
    assert all(p.read_bytes() == data for p, data in originals.items())


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--min-snr", "nan"],
        ["--max-silence", "2"],
        ["--min-wps", "inf"],
        ["--min-wps", "2", "--max-wps", "1"],
    ],
)
def test_filter_bad_limits(dataset, args):
    result = invoke_filter(dataset, *args)
    assert result.exit_code != 0 and "filter failed" in result.output.lower()
    assert not dataset[2].exists()


@pytest.mark.parametrize("index", [0, 1])
def test_filter_missing_input(dataset, index):
    args = list(dataset)
    args[index] = args[index].with_name("missing")
    result = invoke_filter(args, "--exclude-clipped")
    assert result.exit_code != 0 and "missing" in result.output
    assert not dataset[2].exists()


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "path\tpath\nx\ty",
        "path\t\nx\ty",
        "file_name\ttext\nok.wav\tx",
        "path\tsentence\nok.wav",
        "path\nok.wav\textra",
        'path\n"unterminated',
        "path\n\n",
        "path\taudio_file\nok.wav\tbad.wav",
        "path\nok.wav\0",
    ],
)
def test_filter_malformed(dataset, contents):
    dataset[0].write_text(contents, encoding="utf-8")
    result = invoke_filter(dataset, "--exclude-clipped")
    assert result.exit_code != 0 and "filter failed" in result.output.lower()
    assert not dataset[2].exists()


@pytest.mark.parametrize("column", ["file_name", "text", "audio"])
def test_filter_hf_conflicts(dataset, column):
    source, _, output = dataset
    source.write_text(f"path\tsentence\t{column}\nok.wav\tone\tvalue\n", encoding="utf-8")
    hf = source.parent / "metadata.csv"
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(hf))
    assert result.exit_code != 0 and "conflict" in result.output.lower()
    assert not output.exists() and not hf.exists()


def test_filter_hf_outside_tree(dataset, tmp_path):
    (tmp_path / "other").mkdir()
    hf = tmp_path / "other" / "metadata.csv"
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(hf))
    assert result.exit_code != 0 and "outside" in result.output.lower()
    assert not dataset[2].exists() and not hf.exists()


@pytest.mark.parametrize(
    "target",
    ["source.tsv", "clips", "clips/ok.wav", "old.tsv", "clips/../source.tsv", "missing/output.tsv"],
)
def test_filter_unsafe_output(dataset, tmp_path, target):
    source, clips, _ = dataset
    (tmp_path / "old.tsv").write_bytes(b"keep")
    snapshot = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    result = invoke_filter((source, clips, tmp_path / target), "--exclude-clipped")
    assert result.exit_code != 0 and "filter failed" in result.output.lower()
    assert all(p.read_bytes() == data for p, data in snapshot.items())


@pytest.mark.parametrize("target", ["clean.tsv", "clips/../clean.tsv", "old.csv"])
def test_filter_secondary_preflight(dataset, tmp_path, target):
    old = tmp_path / "old.csv"
    old.write_bytes(b"keep")
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(tmp_path / target))
    assert result.exit_code != 0 and "filter failed" in result.output.lower()
    assert not dataset[2].exists() and old.read_bytes() == b"keep"


def test_filter_failed_publication(dataset, tmp_path, monkeypatch):
    hf = tmp_path / "metadata.csv"
    link = os.link
    before = set(tmp_path.iterdir())

    def fail_second(src, dst):
        if dst == hf:
            raise OSError("secondary publication failed")
        link(src, dst)

    monkeypatch.setattr(os, "link", fail_second)
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(hf))
    assert result.exit_code != 0 and "secondary publication failed" in result.output
    assert set(tmp_path.iterdir()) == before | {dataset[2]}
    assert read_rows(dataset[2]) == [["path", "sentence"], ["ok.wav", "one"]]
    assert "TSV publication succeeded" in result.output
    assert "CSV publication failed" in result.output
    assert str(dataset[2]) in result.output and str(hf) in result.output
    assert "Written:" not in result.output


def test_filter_hf_nested_and_empty(dataset, tmp_path):
    source, clips, output = dataset
    folder = clips / "nested"
    folder.mkdir()
    sf.write(folder / "ok.wav", np.full(8000, 0.25), 8000)
    source.write_text("path\tsentence\nnested\\ok.wav\tfour\n", encoding="utf-8")
    hf = clips / "metadata.csv"
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(hf))
    assert result.exit_code == 0
    assert read_rows(hf, ",") == [["file_name", "text"], ["nested/ok.wav", "four"]]
    assert read_rows(output)[1][0] == r"nested\ok.wav"
    empty = tmp_path / "metadata.csv"
    result = invoke_filter(
        (source, clips, tmp_path / "empty.tsv"), "--min-wps", "2", "--hf-output", str(empty)
    )
    assert result.exit_code == 0 and "Warning" in result.output
    assert read_rows(empty, ",") == [["file_name", "text"]]


def test_filter_destination_created_after_preflight(dataset, monkeypatch):
    link = os.link

    def concurrent_write(src, dst):
        dst.write_bytes(b"other writer")
        link(src, dst)

    monkeypatch.setattr(os, "link", concurrent_write)
    result = invoke_filter(dataset, "--exclude-clipped")
    assert result.exit_code != 0 and "Filter failed" in result.output
    assert dataset[2].read_bytes() == b"other writer"


def test_filter_replacement_survives_secondary_failure(dataset, tmp_path, monkeypatch):
    output = dataset[2]
    hf = tmp_path / "metadata.csv"
    link = os.link
    before = set(tmp_path.iterdir())

    def replace_then_fail(src, dst):
        if dst == hf:
            other = tmp_path / "other.tsv"
            other.write_bytes(b"other writer")
            subprocess.run(
                [sys.executable, "-c", "import os, sys; os.replace(*sys.argv[1:])", other, output],
                check=True,
            )
            raise PermissionError("CSV denied")
        link(src, dst)

    monkeypatch.setattr(os, "link", replace_then_fail)
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(hf))
    assert result.exit_code != 0 and "CSV denied" in result.output
    assert output.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == before | {output}
    assert (
        "TSV publication succeeded" in result.output and "CSV publication failed" in result.output
    )
    assert str(output) in result.output and str(hf) in result.output
    assert "Written:" not in result.output


def test_filter_exact_filenames(dataset, tmp_path):
    source, clips, output = dataset
    nested = clips / " unit 1"
    nested.mkdir()
    sf.write(clips / " ok.wav", np.ones(8000), 8000)
    sf.write(nested / " ok.wav", np.full(8000, 0.2), 8000)
    source.write_text(
        "path\tsentence\nok.wav\tplain\n ok.wav\tclipped\n unit 1\\ ok.wav\tnested\n  \tblank\n",
        encoding="utf-8",
    )
    hf = tmp_path / "metadata.csv"
    result = invoke_filter(dataset, "--exclude-clipped", "--hf-output", str(hf))
    assert result.exit_code == 0, result.output
    assert read_rows(output)[1:] == [["ok.wav", "plain"], [r" unit 1\ ok.wav", "nested"]]
    assert read_rows(hf, ",")[1:] == [
        ["clips/ok.wav", "plain"],
        ["clips/ unit 1/ ok.wav", "nested"],
    ]
    assert "clipped: 1" in result.output and "invalid_path: 1" in result.output


@pytest.mark.parametrize(
    "code", [errno.EOPNOTSUPP, errno.ENOSYS, errno.EACCES, errno.EEXIST, errno.EIO]
)
def test_filter_link_diagnostics(dataset, tmp_path, monkeypatch, code):
    before = set(tmp_path.iterdir())

    def unavailable(src, dst):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "link", unavailable)
    result = invoke_filter(dataset, "--exclude-clipped")
    assert result.exit_code != 0 and "Filter failed" in result.output
    if code in (errno.EOPNOTSUPP, errno.ENOSYS):
        assert "hard links" in result.output and "filesystem" in result.output
    else:
        assert os.strerror(code) in result.output and "requires hard links" not in result.output
    assert set(tmp_path.iterdir()) == before


def test_filter_staging_cleanup_preserves_unexpected_files(dataset, monkeypatch):
    extra = []

    def fail_link(src, dst):
        marker = src.parent / "unrelated"
        marker.write_bytes(b"keep")
        extra.append(marker)
        raise PermissionError("publication denied")

    monkeypatch.setattr(os, "link", fail_link)
    result = invoke_filter(dataset, "--exclude-clipped")
    assert result.exit_code != 0 and "cannot clean up" in result.output
    assert not dataset[2].exists()
    assert extra[0].read_bytes() == b"keep"
    assert list(extra[0].parent.iterdir()) == extra
