"""Tests for the CLI version flag and installation diagnostics."""

from types import ModuleType, SimpleNamespace

from typer.testing import CliRunner

from mdc_audit import __version__, cli

runner = CliRunner()
REQUIRED_IMPORTS = ["pandas", "numpy", "soundfile", "librosa", "plotly", "streamlit"]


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
