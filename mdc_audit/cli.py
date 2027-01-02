"""Typer CLI for MDC Dataset Quality & Bias Auditor."""

from __future__ import annotations

import csv
import errno
import os
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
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
        typer.Option("--metadata", "-m", help="Local TSV, CSV or flat Parquet speech metadata."),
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
    language: Annotated[
        str, typer.Option("--language", help="Comma-separated language codes for dataset cards.")
    ] = "",
    max_files: Annotated[
        int,
        typer.Option("--max-files", help="Maximum number of audio files to scan."),
    ] = 200,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save the report."),
    ] = None,
    quarantine_out: Annotated[
        Path | None,
        typer.Option(
            "--quarantine-out",
            help="Optional CSV path to write flagged audio clips and failure reasons.",
        ),
    ] = None,
    snr_threshold_db: Annotated[
        float,
        typer.Option("--snr-threshold-db", help="Flag clips with estimated SNR below this dB value."),
    ] = 20.0,
    report_format: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="Report format: markdown, json, csv, html, or card (defaults to --output extension, else markdown).",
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
    if quarantine_out is not None and audio_dir is None:
        raise typer.BadParameter(
            "--quarantine-out requires --audio-dir.", param_hint="--quarantine-out"
        )

    from mdc_audit.auditor import (
        audit_audio_directory,
        audit_metadata,
        generate_csv_report,
        generate_dataset_card,
        generate_html_report,
        generate_json_report,
        generate_markdown_report,
        load_metadata_tsv,
    )

    report_generators = {
        "markdown": generate_markdown_report,
        "card": generate_dataset_card,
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
            "Choose one of: markdown, json, csv, html, card.", param_hint="--format"
        )

    try:
        metadata_df = load_metadata_tsv(metadata) if metadata else None
    except (OSError, ValueError) as exc:
        typer.echo(f"Cannot load metadata: {exc}", err=True)
        raise typer.Exit(code=1) from exc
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
        **({"language": language} if report_format == "card" else {}),
    )

    if output:
        output.write_text(report, encoding="utf-8", newline="" if report_format == "csv" else None)
        if not quiet:
            typer.echo(f"Report written to {output}")
    elif not quiet:
        typer.echo(report)

    if quarantine_out is not None:
        from mdc_audit.auditor import generate_quarantine_csv

        quarantine_out.parent.mkdir(parents=True, exist_ok=True)
        quarantine_csv = generate_quarantine_csv(
            audio_result,
            snr_threshold_db=snr_threshold_db,
        )
        quarantine_out.write_text(quarantine_csv, encoding="utf-8", newline="")
        if not quiet:
            typer.echo(f"Quarantine list written to {quarantine_out}")

    has_warnings = bool(
        (meta_result and meta_result.warnings) or (audio_result and audio_result.warnings)
    )
    if strict and has_warnings:
        raise typer.Exit(code=1)


def _load_filter_metadata(source: Path):
    """Read literal fields without pandas inference, header mangling or skipped records."""
    import pandas as pd

    delimiter = {".tsv": "\t", ".csv": ","}.get(source.suffix.lower())
    if delimiter is None:
        raise ValueError("Expected TSV or CSV metadata")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter, strict=True)
        header = next(reader, [])
        if not header or any(not col.strip() or "\0" in col for col in header):
            raise ValueError("Missing or invalid metadata header")
        if len(set(header)) != len(header):
            raise ValueError("Duplicate metadata columns")
        for pair in ({"path", "audio_file"}, {"sentence", "transcription"}):
            if pair.issubset(header):
                raise ValueError(f"Ambiguous metadata columns: {', '.join(sorted(pair))}")
        rows = []
        for row in reader:
            if len(row) != len(header) or any("\0" in value for value in row):
                raise ValueError(f"Malformed metadata record ending at line {reader.line_num}")
            rows.append(row)
    return pd.DataFrame(rows, columns=header, dtype=object)


def _hf_metadata(frame, audio_dir: Path, destination: Path):
    """AudioFolder metadata must be beside or above the referenced files."""
    for col in frame.columns:
        if col in {"file_name", "text", "audio"} or col.endswith("_file_name"):
            raise ValueError(f"Conflicting Hugging Face column: {col}")
    transcript = "sentence" if "sentence" in frame else "transcription"
    if transcript not in frame:
        raise ValueError("Hugging Face export requires sentence or transcription")
    audio = "path" if "path" in frame else "audio_file"
    result = frame.rename(columns={audio: "file_name", transcript: "text"})
    root = audio_dir.resolve(strict=True)
    references = []
    for value in frame[audio]:
        clip = (root / value.replace("\\", "/")).resolve(strict=True)
        if not clip.is_relative_to(root) or not clip.is_file():
            raise ValueError("Audio reference changed during filtering")
        if not clip.is_relative_to(destination.parent):
            raise ValueError(
                "Audio outside CSV directory. Place the CSV beside or above the audio."
            )
        relative = clip.relative_to(destination.parent).as_posix()
        if not (destination.parent / relative).samefile(clip):
            raise ValueError("Cannot verify exported audio reference")
        references.append(relative)
    result["file_name"] = references
    return result


def _destination(path: Path, suffix: str, source: Path) -> Path:
    if path.suffix.lower() != suffix or ":" in path.name or path.is_symlink():
        raise ValueError(f"Expected a new {suffix} file: {path}")
    target = path.parent.resolve(strict=True) / path.name
    if not target.parent.is_dir() or target == source or target.exists():
        raise ValueError(f"Output already exists or is unsafe: {target}")
    return target


def _publish_filter_outputs(outputs):
    """Prepare all files privately, then publish each without replacing existing paths."""
    staged = {}
    published = []

    def cleanup(path, remove):
        try:
            remove()
        except OSError as exc:
            typer.echo(f"Warning: cannot clean up {path}: {exc}", err=True)

    with ExitStack() as stack:
        for target, frame, delimiter in outputs:
            # Keep cleanup inside a fresh private directory on the target filesystem.
            # Never recursively remove unexpected entries or unlink a published path.
            directory = Path(mkdtemp(prefix=".mdc-filter-", dir=target.parent))
            stack.callback(cleanup, directory, directory.rmdir)
            with NamedTemporaryFile(
                mode="w", dir=directory, encoding="utf-8", newline="", delete=False
            ) as stream:
                temp = Path(stream.name)
                stack.callback(cleanup, temp, temp.unlink)
                staged[target] = temp
                writer = csv.writer(stream, delimiter=delimiter)
                writer.writerow(frame.columns)
                writer.writerows(frame.itertuples(index=False, name=None))

        for target, temp in staged.items():
            try:
                os.link(temp, target)
            except OSError as exc:
                if published:
                    typer.echo(
                        f"TSV publication succeeded at {published[0]}. "
                        f"CSV publication failed at {target}. Check both paths before retrying.",
                        err=True,
                    )
                if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS) or getattr(
                    exc, "winerror", None
                ) in (1, 50):
                    raise OSError(
                        f"Publishing {target} requires hard links. "
                        "Choose a destination on a filesystem that supports them."
                    ) from exc
                raise
            published.append(target)


@app.command("filter")
def filter_command(
    metadata: Annotated[
        Path,
        typer.Option(
            "--metadata", "-m", exists=True, dir_okay=False, help="Source TSV or CSV metadata."
        ),
    ],
    audio_dir: Annotated[
        Path,
        typer.Option(
            "--audio-dir",
            "-a",
            exists=True,
            file_okay=False,
            help="Root directory for relative clip paths.",
        ),
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="New cleaned .tsv file.")],
    max_silence: Annotated[
        float | None, typer.Option(help="Maximum silence ratio (0 to 1).")
    ] = None,
    min_snr: Annotated[float | None, typer.Option(help="Minimum estimated SNR in dB.")] = None,
    exclude_clipped: Annotated[
        bool, typer.Option("--exclude-clipped", help="Exclude clipped audio.")
    ] = False,
    min_wps: Annotated[float | None, typer.Option(help="Minimum words per second.")] = None,
    max_wps: Annotated[float | None, typer.Option(help="Maximum words per second.")] = None,
    hf_output: Annotated[
        Path | None,
        typer.Option(
            help="Optional new metadata.csv beside or above the audio. No audio is copied."
        ),
    ] = None,
) -> None:
    """Keep clips meeting all enabled criteria. Enable at least one.

    Bounds are inclusive. Missing required measurements exclude the row.
    Output directories must exist. Existing files are never replaced.
    """
    from mdc_audit.auditor import filter_metadata

    try:
        source = metadata.resolve(strict=True)
        tsv = _destination(output, ".tsv", source)
        hf = _destination(hf_output, ".csv", source) if hf_output is not None else None
        result = filter_metadata(
            _load_filter_metadata(metadata),
            audio_dir,
            max_silence=max_silence,
            min_snr=min_snr,
            exclude_clipped=exclude_clipped,
            min_wps=min_wps,
            max_wps=max_wps,
        )
        outputs = [(tsv, result.metadata, "\t")]
        if hf is not None:
            outputs.append((hf, _hf_metadata(result.metadata, audio_dir, hf), ","))
        _publish_filter_outputs(outputs)
    except (OSError, ValueError, csv.Error, RuntimeError) as exc:
        typer.echo(f"Filter failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Total: {result.total_rows}  Retained: {result.retained_rows}  Excluded: {result.excluded_rows}"
    )
    typer.echo("Exclusion reasons (counts can overlap):")
    for reason, count in sorted(result.exclusion_counts.items()):
        typer.echo(f"  {reason}: {count}")
    if not result.retained_rows:
        typer.echo("Warning: no rows retained. Only headers were written.", err=True)
    for path, _, _ in outputs:
        typer.echo(f"Written: {path}")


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
    df = load_metadata_tsv(tsv_path)
    meta_result = audit_metadata(df)
    audio_result = audit_audio_directory(clips_dir, metadata=df)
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
    quarantine_out: Annotated[
        Path | None,
        typer.Option(
            "--quarantine-out",
            help="Optional CSV path to write flagged audio clips and failure reasons.",
        ),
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


@app.command("eval")
def eval_command(
    ground_truth: Annotated[
        Path,
        typer.Option(
            "--ground-truth",
            "-g",
            exists=True,
            dir_okay=False,
            help="Ground-truth metadata TSV/CSV/Parquet (e.g. validated.tsv).",
        ),
    ],
    predictions: Annotated[
        Path,
        typer.Option(
            "--predictions",
            "-p",
            exists=True,
            dir_okay=False,
            help="ASR prediction CSV/TSV file with 'path' and 'prediction' columns.",
        ),
    ],
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", help="Maximum number of worst-error examples to display."),
    ] = 10,
    normalize: Annotated[
        bool,
        typer.Option(
            "--normalize/--no-normalize",
            help="Normalize case and Unicode punctuation before scoring WER/CER.",
        ),
    ] = True,
    report_format: Annotated[
        str | None,
        typer.Option(
            "--format",
            help="Output format: markdown, json, or csv (defaults to --output extension, else markdown).",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save the evaluation report."),
    ] = None,
    quiet: Annotated[
        bool,
        typer.Option("--quiet", "-q", help="Suppress stdout when writing --output to a file."),
    ] = False,
) -> None:
    """Evaluate ASR predictions deterministically against ground-truth transcripts."""
    from mdc_audit.auditor import (
        evaluate_asr_predictions,
        generate_eval_csv_report,
        generate_eval_json_report,
        generate_eval_markdown_report,
        load_ground_truth_table,
        load_predictions_table,
    )

    if top_k < 0:
        raise typer.BadParameter("--top-k must be 0 or greater.", param_hint="--top-k")

    generators = {
        "markdown": generate_eval_markdown_report,
        "json": generate_eval_json_report,
        "csv": generate_eval_csv_report,
    }
    if report_format is None:
        suffix = output.suffix.lower() if output else ""
        report_format = {".json": "json", ".csv": "csv", ".md": "markdown"}.get(suffix, "markdown")
    else:
        report_format = report_format.lower()
    if report_format not in generators:
        raise typer.BadParameter("Choose one of: markdown, json, csv.", param_hint="--format")

    try:
        gt_df = load_ground_truth_table(ground_truth)
        pred_df = load_predictions_table(predictions)
        result = evaluate_asr_predictions(gt_df, pred_df, top_k=top_k, normalize=normalize)
    except (OSError, TypeError, ValueError) as exc:
        typer.echo(f"Evaluation failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    report = generators[report_format](result)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8", newline="" if report_format == "csv" else None)
        if not quiet:
            typer.echo(f"Report written to {output}")
    elif not quiet:
        typer.echo(report)


if __name__ == "__main__":
    app()
