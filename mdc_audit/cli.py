"""Typer CLI for MDC Dataset Quality & Bias Auditor."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Annotated

import typer

from mdc_audit import __version__

_REQUIRED_IMPORTS = ("pandas", "numpy", "soundfile", "librosa", "plotly", "streamlit")

app = typer.Typer(
    name="mdc-audit",
    help="Deterministic quality, demographic balance, and audio health auditor for Mozilla Data Collective datasets.",
    add_completion=False,
)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show the package version."
        ),
    ] = False,
) -> None:
    """Inspect the installation or audit a dataset."""


@app.command()
def doctor() -> None:
    """Check that the required audit and dashboard dependencies import."""
    typer.echo(f"mdc-audit {__version__}")
    failed = False
    for name in _REQUIRED_IMPORTS:
        try:
            import_module(name)
        except Exception as exc:  # noqa: BLE001 - report every import failure
            # Native dependencies can fail with errors other than ImportError.
            typer.echo(f"[FAIL] {name}: {type(exc).__name__}: {exc}", err=True)
            failed = True
        else:
            typer.echo(f"[OK] {name}")
    if failed:
        typer.echo("Check the errors above and reinstall the dependencies if needed.", err=True)
        raise typer.Exit(code=1)


@app.command()
def run(
    metadata: Annotated[
        Path | None,
        typer.Option("--metadata", "-m", help="Path to Common Voice / MDC metadata TSV or CSV."),
    ] = None,
    audio_dir: Annotated[
        Path | None,
        typer.Option("--audio-dir", "-a", help="Directory containing audio clips."),
    ] = None,
    dataset_name: Annotated[
        str,
        typer.Option("--name", "-n", help="Dataset display name."),
    ] = "Mozilla Data Collective Sample",
    license_name: Annotated[
        str,
        typer.Option("--license", "-l", help="Dataset license label."),
    ] = "CC-BY-4.0 (verify on MDC)",
    max_files: Annotated[
        int,
        typer.Option("--max-files", help="Maximum number of audio files to scan."),
    ] = 200,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save the report."),
    ] = None,
    snr_threshold_db: Annotated[
        float,
        typer.Option("--snr-threshold-db", help="Flag clips with estimated SNR below this dB value."),
    ] = 20.0,
    report_format: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="Report format: markdown, json, csv, or html (defaults to --output extension, else markdown).",
        ),
    ] = None,
    strict: Annotated[
        bool,
        typer.Option(
            "--strict",
            help="Exit with code 1 if any metadata or audio warnings are triggered.",
        ),
    ] = False,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet",
            "-q",
            help="Suppress stdout when writing --output to a file.",
        ),
    ] = False,
) -> None:
    """Audit metadata and/or an audio directory and print a report."""
    if metadata is None and audio_dir is None:
        typer.echo("Provide --metadata and/or --audio-dir (or run `mdc-audit demo`).", err=True)
        raise typer.Exit(code=1)

    from mdc_audit.auditor import (
        audit_audio_directory,
        audit_metadata,
        generate_csv_report,
        generate_html_report,
        generate_json_report,
        generate_markdown_report,
        load_metadata_tsv,
    )

    report_generators = {
        "markdown": generate_markdown_report,
        "json": generate_json_report,
        "csv": generate_csv_report,
        "html": generate_html_report,
    }
    if report_format is None:
        suffix = output.suffix.lower() if output else ""
        report_format = {
            ".html": "html",
            ".htm": "html",
            ".json": "json",
            ".csv": "csv",
            ".md": "markdown",
        }.get(suffix, "markdown")
    else:
        report_format = report_format.lower()
    if report_format not in report_generators:
        raise typer.BadParameter(
            "Choose one of: markdown, json, csv, html.", param_hint="--format"
        )

    metadata_df = load_metadata_tsv(metadata) if metadata else None
    meta_result = audit_metadata(metadata_df) if metadata_df is not None else None

    audio_result = (
        audit_audio_directory(
            audio_dir,
            max_files=max_files,
            metadata=metadata_df,
            snr_threshold_db=snr_threshold_db,
        )
        if audio_dir
        else None
    )

    report = report_generators[report_format](
        dataset_name=dataset_name,
        meta=meta_result,
        audio=audio_result,
        license_name=license_name,
    )

    if output:
        output.write_text(report, encoding="utf-8", newline="" if report_format == "csv" else None)
        if not quiet:
            typer.echo(f"Report written to {output}")
    elif not quiet:
        typer.echo(report)

    has_warnings = bool(
        (meta_result and meta_result.warnings) or (audio_result and audio_result.warnings)
    )
    if strict and has_warnings:
        raise typer.Exit(code=1)


@app.command()
def demo(
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Where to generate sample data."),
    ] = Path("sample_mdc_dataset"),
) -> None:
    """Generate a synthetic MDC dataset and run a full audit on it."""
    from mdc_audit.auditor import (
        audit_audio_directory,
        audit_metadata,
        generate_markdown_report,
        load_metadata_tsv,
    )
    from mdc_audit.sample_data import create_sample_dataset

    tsv_path, clips_dir = create_sample_dataset(out_dir)
    meta_result = audit_metadata(load_metadata_tsv(tsv_path))
    audio_result = audit_audio_directory(clips_dir)
    report = generate_markdown_report(
        dataset_name="Synthetic MDC Demo Dataset",
        meta=meta_result,
        audio=audio_result,
        license_name="CC0-1.0 (Synthetic Demo)",
    )
    typer.echo(report)


@app.command()
def batch(
    parent_dir: Annotated[
        Path,
        typer.Argument(help="Parent directory containing language subfolders."),
    ],
    max_files: Annotated[
        int,
        typer.Option("--max-files", help="Maximum audio files to scan per language."),
    ] = 200,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save the report."),
    ] = None,
    snr_threshold_db: Annotated[
        float,
        typer.Option("--snr-threshold-db", help="Flag clips with estimated SNR below this dB value."),
    ] = 20.0,
    report_format: Annotated[
        str,
        typer.Option("--format", help="Report format: markdown or csv."),
    ] = "markdown",
) -> None:
    """Audit every language dataset inside a parent directory."""
    from mdc_audit.auditor import (
        generate_batch_csv_report,
        generate_batch_markdown_report,
        run_batch_audit,
    )

    report_format = report_format.lower()
    report_generators = {
        "markdown": generate_batch_markdown_report,
        "csv": generate_batch_csv_report,
    }
    if report_format not in report_generators:
        raise typer.BadParameter("Choose one of: markdown, csv.", param_hint="--format")
    try:
        result = run_batch_audit(
            parent_dir,
            max_files=max_files,
            snr_threshold_db=snr_threshold_db,
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    report = report_generators[report_format](result)
    if output:
        output.write_text(report, encoding="utf-8", newline="" if report_format == "csv" else None)
        typer.echo(f"Report written to {output}")
    else:
        typer.echo(report)


if __name__ == "__main__":
    app()
