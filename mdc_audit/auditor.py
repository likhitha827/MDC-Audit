"""Core deterministic auditing logic for Mozilla Data Collective speech datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}


@dataclass
class MetadataAuditResult:
    """Summary of demographic, text, and completeness checks on dataset metadata."""

    total_clips: int
    unique_speakers: int | None
    missing_values: dict[str, int]
    gender_distribution: dict[str, int]
    age_distribution: dict[str, int]
    accent_distribution: dict[str, int]
    avg_sentence_words: float | None
    warnings: list[str] = field(default_factory=list)


@dataclass
class AudioFileMetrics:
    """Quality metrics for a single audio clip."""

    filename: str
    duration_sec: float
    sample_rate: int
    channels: int
    rms_db: float
    peak_amplitude: float
    is_clipped: bool
    silence_ratio: float


@dataclass
class AudioAuditResult:
    """Aggregated audio quality summary across a directory of clips."""

    files_scanned: int
    total_duration_sec: float
    avg_duration_sec: float
    sample_rates: dict[int, int]
    clipped_files: int
    high_silence_files: int
    file_metrics: list[AudioFileMetrics] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_metadata_tsv(path: str | Path) -> pd.DataFrame:
    """Load a Common Voice / MDC metadata TSV or CSV file."""
    file_path = Path(path)
    sep = "\t" if file_path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(file_path, sep=sep, low_memory=False)


def _normalized_counts(df: pd.DataFrame, column: str, top_n: int = 15) -> dict[str, int]:
    if column not in df.columns:
        return {}
    series = df[column].fillna("unspecified").astype(str).str.strip()
    series = series.replace("", "unspecified")
    counts = series.value_counts().head(top_n)
    return {str(k): int(v) for k, v in counts.items()}


def audit_metadata(
    df: pd.DataFrame,
    gender_imbalance_threshold: float = 0.70,
) -> MetadataAuditResult:
    """Audit metadata DataFrame for demographic balance, missing fields, and warnings."""
    total_clips = len(df)
    warnings: list[str] = []

    unique_speakers: int | None = None
    if "client_id" in df.columns:
        unique_speakers = int(df["client_id"].nunique(dropna=True))

    key_columns = ["path", "sentence", "gender", "age", "accents", "accent"]
    missing_values = {
        col: int(df[col].isna().sum()) for col in key_columns if col in df.columns
    }

    gender_dist = _normalized_counts(df, "gender")
    age_dist = _normalized_counts(df, "age")
    accent_col = "accents" if "accents" in df.columns else "accent"
    accent_dist = _normalized_counts(df, accent_col)

    avg_sentence_words: float | None = None
    if "sentence" in df.columns and total_clips > 0:
        word_counts = df["sentence"].dropna().astype(str).str.split().str.len()
        if not word_counts.empty:
            avg_sentence_words = round(float(word_counts.mean()), 2)

    # Flag obvious demographic imbalances
    if gender_dist and total_clips > 0:
        known_gender = {k: v for k, v in gender_dist.items() if k != "unspecified"}
        if known_gender:
            top_gender, top_count = max(known_gender.items(), key=lambda item: item[1])
            ratio = top_count / sum(known_gender.values())
            if ratio > gender_imbalance_threshold:
                warnings.append(
                    f"Gender imbalance: '{top_gender}' accounts for {ratio:.0%} of labeled clips."
                )

    unlabeled_gender = gender_dist.get("unspecified", 0)
    if total_clips > 0 and (unlabeled_gender / total_clips) > 0.50:
        warnings.append(
            f"High missing metadata: {unlabeled_gender / total_clips:.0%} of clips lack gender labels."
        )

    if accent_dist and total_clips > 0:
        unlabeled_accent = accent_dist.get("unspecified", 0)
        if (unlabeled_accent / total_clips) > 0.50:
            warnings.append(
                f"High missing metadata: {unlabeled_accent / total_clips:.0%} of clips lack accent labels."
            )

    return MetadataAuditResult(
        total_clips=total_clips,
        unique_speakers=unique_speakers,
        missing_values=missing_values,
        gender_distribution=gender_dist,
        age_distribution=age_dist,
        accent_distribution=accent_dist,
        avg_sentence_words=avg_sentence_words,
        warnings=warnings,
    )


def audit_audio_file(
    file_path: str | Path,
    clip_threshold: float = 0.99,
    silence_threshold: float = 0.01,
) -> AudioFileMetrics:
    """Compute deterministic audio quality metrics for a single audio file."""
    path = Path(file_path)
    data, sample_rate = sf.read(path, always_2d=True)
    channels = int(data.shape[1])
    mono = np.mean(data, axis=1).astype(np.float32)

    duration_sec = round(float(len(mono) / sample_rate), 3) if sample_rate > 0 else 0.0
    peak_amplitude = round(float(np.max(np.abs(mono))), 4) if len(mono) > 0 else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) > 0 else 0.0
    rms_db = round(float(20.0 * np.log10(max(rms, 1e-9))), 2)

    is_clipped = peak_amplitude >= clip_threshold
    silence_ratio = (
        round(float(np.mean(np.abs(mono) < silence_threshold)), 3) if len(mono) > 0 else 1.0
    )

    return AudioFileMetrics(
        filename=path.name,
        duration_sec=duration_sec,
        sample_rate=int(sample_rate),
        channels=channels,
        rms_db=rms_db,
        peak_amplitude=peak_amplitude,
        is_clipped=is_clipped,
        silence_ratio=silence_ratio,
    )


def audit_audio_directory(
    audio_dir: str | Path,
    max_files: int = 200,
    silence_warn_ratio: float = 0.50,
    clip_threshold: float = 0.99,
) -> AudioAuditResult:
    """Scan audio files in a directory and aggregate quality metrics."""
    directory = Path(audio_dir)
    audio_files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )[:max_files]

    metrics: list[AudioFileMetrics] = []
    sample_rates: dict[int, int] = {}
    warnings: list[str] = []

    for file_path in audio_files:
        try:
            item = audit_audio_file(file_path, clip_threshold=clip_threshold)
        except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive for corrupt files
            warnings.append(f"Failed to read {file_path.name}: {exc}")
            continue
        metrics.append(item)
        sample_rates[item.sample_rate] = sample_rates.get(item.sample_rate, 0) + 1

    files_scanned = len(metrics)
    total_duration = round(sum(m.duration_sec for m in metrics), 2)
    avg_duration = round(total_duration / files_scanned, 2) if files_scanned > 0 else 0.0
    clipped_files = sum(1 for m in metrics if m.is_clipped)
    high_silence_files = sum(1 for m in metrics if m.silence_ratio >= silence_warn_ratio)

    if len(sample_rates) > 1:
        warnings.append(
            f"Inconsistent sample rates detected: {sorted(sample_rates.keys())}."
        )
    if clipped_files > 0:
        warnings.append(f"{clipped_files} clip(s) show amplitude clipping (>= {clip_threshold:.2f}).")
    if high_silence_files > 0:
        warnings.append(
            f"{high_silence_files} clip(s) contain >= {silence_warn_ratio:.0%} silence/dead air."
        )

    return AudioAuditResult(
        files_scanned=files_scanned,
        total_duration_sec=total_duration,
        avg_duration_sec=avg_duration,
        sample_rates=sample_rates,
        clipped_files=clipped_files,
        high_silence_files=high_silence_files,
        file_metrics=metrics,
        warnings=warnings,
    )


def generate_markdown_report(
    dataset_name: str,
    meta: MetadataAuditResult | None = None,
    audio: AudioAuditResult | None = None,
    license_name: str = "Verify on Mozilla Data Collective",
) -> str:
    """Render a clean Markdown audit report suitable for GitHub or dataset cards."""
    lines: list[str] = [
        f"# MDC Dataset Audit Report: {dataset_name}",
        "",
        f"**Dataset License:** `{license_name}`",
        "",
    ]

    if meta is not None:
        lines.extend(
            [
                "## 1. Metadata & Demographic Balance",
                f"- **Total Clips:** {meta.total_clips}",
                f"- **Unique Speakers:** {meta.unique_speakers if meta.unique_speakers is not None else 'N/A'}",
                f"- **Avg. Sentence Length (words):** {meta.avg_sentence_words if meta.avg_sentence_words is not None else 'N/A'}",
                "",
                "### Gender Distribution",
                *_format_dict_bullets(meta.gender_distribution),
                "",
                "### Age Distribution",
                *_format_dict_bullets(meta.age_distribution),
                "",
                "### Top Accents",
                *_format_dict_bullets(meta.accent_distribution),
                "",
            ]
        )

    if audio is not None:
        lines.extend(
            [
                "## 2. Audio Health",
                f"- **Files Scanned:** {audio.files_scanned}",
                f"- **Total Duration:** {audio.total_duration_sec}s (avg {audio.avg_duration_sec}s/clip)",
                f"- **Sample Rates (Hz):** {audio.sample_rates}",
                f"- **Clipped Files:** {audio.clipped_files}",
                f"- **High-Silence Files:** {audio.high_silence_files}",
                "",
            ]
        )

    all_warnings: list[str] = []
    if meta:
        all_warnings.extend(meta.warnings)
    if audio:
        all_warnings.extend(audio.warnings)

    lines.append("## 3. Warnings & Action Items")
    if all_warnings:
        lines.extend(f"- ⚠️ {w}" for w in all_warnings)
    else:
        lines.append("- ✅ No major quality or balance warnings detected.")
    lines.append("")

    return "\n".join(lines)


def _format_dict_bullets(mapping: dict[Any, int]) -> list[str]:
    if not mapping:
        return ["- _Not available_"]
    return [f"- **{k}:** {v}" for k, v in mapping.items()]
