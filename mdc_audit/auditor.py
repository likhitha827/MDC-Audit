"""Core deterministic auditing logic for Mozilla Data Collective speech datasets."""

from __future__ import annotations

import csv
import html
import io
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from mdc_audit import spectrum

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

# Column mapping for Mozilla Data Collective Spontaneous Speech metadata.
# Source fields are documented in the Common Voice cv-dataset repository
# (datasets/spontaneous-speech/README.md) and in MDC dataset datasheets.
SPONTANEOUS_SPEECH_COLUMNS = (
    "client_id",
    "audio_id",
    "audio_file",
    "duration_ms",
    "prompt_id",
    "prompt",
    "transcription",
    "votes",
    "age",
    "gender",
    "accents",
    "variant",
    "language",
    "prompt_upvotes",
    "prompt_reports",
    "is_edited",
    "split",
    "char_per_sec",
    "quality_tags",
)
SPONTANEOUS_SPEECH_FIELD_MAP = {
    "audio_file": "path",
    "transcription": "sentence",
}
_LICENSE_RULES = {
    "CC0-1.0": {
        "notice": (
            "No attribution is required under CC0. "
            "Crediting the original creator and source is appreciated."
        ),
    },
    "CC-BY-4.0": {
        "notice": (
            "Attribution is required. Credit the creator, provide the source "
            "and license information, link to the license, and indicate "
            "whether changes were made."
        ),
    },
    "CC-BY-SA-4.0": {
        "notice": (
            "Attribution is required. Credit the creator, provide the source "
            "and license information, link to the license, and indicate "
            "whether changes were made. Adaptations must be shared under "
            "the same or a compatible license."
        ),
    },
}


def _license_info(license_name: str) -> dict[str, str]:
    """Return deterministic attribution guidance for a known license."""
    normalized = license_name.strip().upper()

    # Accept an exact identifier or an identifier followed by a description.
    license_id = next(
        (
            identifier
            for identifier in _LICENSE_RULES
            if normalized == identifier
            or normalized.startswith(f"{identifier} (")
        ),
        None,
    )

    if license_id is None:
        return {
            "license_id": normalized,
            "license_status": "unverified",
            "license_notice": (
                "License not recognized or verified. Check the original "
                "Mozilla Data Collective dataset terms before using, "
                "redistributing, or publishing derivatives."
            ),
        }

    return {
        "license_id": license_id,
        "license_status": "recognized",
        "license_notice": _LICENSE_RULES[license_id]["notice"],
    }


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
    dc_offset: float
    zero_crossing_rate: float
    snr_db: float | None = None
    snr_flag: str | None = None
    sentence_word_count: int | None = None
    speaking_rate_wps: float | None = None
    speaking_rate_flag: str | None = None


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
    noisy_files: int = 0
    missing_on_disk_clips: int = 0
    orphan_audio_files: int = 0
    gender_duration_hours: dict[str, float] = field(default_factory=dict)
    accent_duration_hours: dict[str, float] = field(default_factory=dict)


def adapt_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize supported MDC metadata schemas into the canonical column names.

    Existing canonical columns (``path`` and ``sentence``) always take precedence,
    so validated.tsv files from Common Voice and previously adapted frames are
    returned with the same values. The Spontaneous Speech schema stores the clip
    filename in ``audio_file`` and the transcript in ``transcription``; those are
    copied to ``path`` and ``sentence`` while all original columns are preserved.
    Missing or optional columns are left absent without raising an error.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Metadata must be a pandas DataFrame")
    adapted = df.copy()
    for source, target in SPONTANEOUS_SPEECH_FIELD_MAP.items():
        if target not in adapted.columns and source in adapted.columns:
            adapted[target] = adapted[source]
    return adapted


def detect_metadata_schema(df: pd.DataFrame) -> str:
    """Identify the metadata layout without modifying the frame."""
    columns = set(df.columns)
    if {"path", "sentence"}.issubset(columns):
        return "common_voice"
    if {"audio_file", "transcription"}.issubset(columns):
        return "spontaneous_speech"
    if {"audio_file", "transcription"} & columns:
        return "spontaneous_speech_partial"
    return "unknown"


def load_metadata_tsv(path: str | Path) -> pd.DataFrame:
    """Load an MDC metadata TSV or CSV file and normalize its schema."""
    file_path = Path(path)
    sep = "\t" if file_path.suffix.lower() == ".tsv" else ","
    return adapt_metadata(pd.read_csv(file_path, sep=sep, low_memory=False))


def _column_series(df: pd.DataFrame, column: str) -> pd.Series | None:
    """Return a single Series for a column, tolerating duplicate column names."""
    if column not in df.columns:
        return None
    selected = df.loc[:, column]
    if isinstance(selected, pd.DataFrame):
        return selected.iloc[:, 0]
    return selected


def _normalized_counts(df: pd.DataFrame, column: str, top_n: int = 15) -> dict[str, int]:
    series = _column_series(df, column)
    if series is None:
        return {}
    series = series.fillna("unspecified").astype(str).str.strip()
    series = series.replace("", "unspecified")
    counts = series.value_counts().head(top_n)
    return {str(k): int(v) for k, v in counts.items()}


def audit_metadata(
    df: pd.DataFrame,
    gender_imbalance_threshold: float = 0.70,
) -> MetadataAuditResult:
    """Audit metadata DataFrame for demographic balance, missing fields, and warnings."""
    df = adapt_metadata(df)
    total_clips = len(df)
    warnings: list[str] = []

    unique_speakers: int | None = None
    speaker_series = _column_series(df, "client_id")
    if speaker_series is not None:
        unique_speakers = int(speaker_series.nunique(dropna=True))
    # Flag speaker dominance
    if speaker_series is not None and total_clips > 0:
        speaker_counts = speaker_series.dropna().astype(str).value_counts()

        if not speaker_counts.empty:
            top_speaker = speaker_counts.idxmax()
            top_count = int(speaker_counts.max())
            ratio = top_count / total_clips

            if ratio > 0.30:
                warnings.append(
                    f"Speaker dominance: '{top_speaker}' accounts for "
                    f"{ratio:.0%} of all clips."
                )

    key_columns = ["path", "sentence", "gender", "age", "accents", "accent"]
    missing_values = {}
    for col in key_columns:
        series = _column_series(df, col)
        if series is not None:
            missing_values[col] = int(series.isna().sum())

    gender_dist = _normalized_counts(df, "gender")
    age_dist = _normalized_counts(df, "age")
    accent_col = "accents" if "accents" in df.columns else "accent"
    accent_dist = _normalized_counts(df, accent_col)

    avg_sentence_words: float | None = None
    sentence_series = _column_series(df, "sentence")
    if sentence_series is not None and total_clips > 0:
        word_counts = sentence_series.dropna().astype(str).str.split().str.len()
        if not word_counts.empty:
            avg_sentence_words = round(float(word_counts.mean()), 2)
    if sentence_series is not None:
        duplicate_count = int(sentence_series.dropna().astype(str).duplicated().sum())
        if duplicate_count > 0:
            warnings.append(f"Duplicate sentences: {duplicate_count} duplicate sentence entries found.")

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


def _estimate_snr_db(audio: np.ndarray, sample_rate: int) -> float | None:
    """Estimate SNR from short-time frame power using the quietest frames as noise.

    This deterministic energy-based estimate is intended as a dataset triage
    metric, not a replacement for a speech-aware noise estimator.
    """
    if audio.size == 0 or sample_rate <= 0:
        return None

    frame_length = max(1, round(sample_rate * 0.02))
    frame_powers = np.asarray(
        [
            float(np.mean(frame.astype(np.float64) ** 2))
            for frame in (audio[start : start + frame_length]
                          for start in range(0, len(audio), frame_length))
            if frame.size
        ],
        dtype=np.float64,
    )
    if frame_powers.size == 0:
        return None

    total_power = float(np.mean(frame_powers))
    noise_power = float(np.percentile(frame_powers, 10))
    if total_power <= 1e-12 or noise_power <= 1e-12:
        return None

    signal_power = max(total_power - noise_power, 0.0)
    if signal_power <= 1e-12:
        return 0.0

    return round(float(10.0 * np.log10(signal_power / noise_power)), 2)


class _NonFiniteAudioError(ValueError):
    """A recording contains a non-finite sample in at least one channel."""


def audit_audio_file(
    file_path: str | Path,
    clip_threshold: float = 0.99,
    silence_threshold: float = 0.01,
    sentence: str | None = None,
    slow_speaking_rate_wps: float = 1.0,
    fast_speaking_rate_wps: float = 4.0,
    snr_threshold_db: float = 20.0,
    *,
    reject_nonfinite: bool = False,
) -> AudioFileMetrics:
    """Compute deterministic audio quality metrics for a single audio file."""
    path = Path(file_path)
    data, sample_rate = sf.read(path, always_2d=True)
    if reject_nonfinite and not np.isfinite(data).all():
        raise _NonFiniteAudioError("Non-finite audio samples")
    channels = int(data.shape[1])
    mono = np.mean(data, axis=1).astype(np.float32)
    # DC offset: absolute mean amplitude
    dc_offset = (
        round(float(abs(np.mean(mono))), 6)
        if len(mono) > 0 else 0.0
    )

    # Zero Crossing Rate: fraction of adjacent samples with opposite signs
    zero_crossing_rate = (
        round(float(np.mean(mono[:-1] * mono[1:] < 0)), 6)
        if len(mono) > 1 else 0.0
    )

    duration_sec = round(float(len(mono) / sample_rate), 3) if sample_rate > 0 else 0.0
    peak_amplitude = round(float(np.max(np.abs(mono))), 4) if len(mono) > 0 else 0.0
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) > 0 else 0.0
    rms_db = round(float(20.0 * np.log10(max(rms, 1e-9))), 2)

    is_clipped = peak_amplitude >= clip_threshold
    snr_db = _estimate_snr_db(mono, int(sample_rate))
    snr_flag = "noisy" if snr_db is not None and snr_db < snr_threshold_db else None
    silence_ratio = (
        round(float(np.mean(np.abs(mono) < silence_threshold)), 3) if len(mono) > 0 else 1.0
    )

    sentence_word_count = len(sentence.split()) if sentence and sentence.strip() else None
    speaking_rate_wps = (
        round(sentence_word_count / duration_sec, 3)
        if sentence_word_count is not None and duration_sec > 0
        else None
    )
    speaking_rate_flag = None
    if speaking_rate_wps is not None:
        if speaking_rate_wps < slow_speaking_rate_wps:
            speaking_rate_flag = "slow"
        elif speaking_rate_wps > fast_speaking_rate_wps:
            speaking_rate_flag = "fast"

    return AudioFileMetrics(
        filename=path.name,
        duration_sec=duration_sec,
        sample_rate=int(sample_rate),
        channels=channels,
        rms_db=rms_db,
        peak_amplitude=peak_amplitude,
        is_clipped=is_clipped,
        silence_ratio=silence_ratio,
        dc_offset=dc_offset,
        zero_crossing_rate=zero_crossing_rate,
        snr_db=snr_db,
        snr_flag=snr_flag,
        sentence_word_count=sentence_word_count,
        speaking_rate_wps=speaking_rate_wps,
        speaking_rate_flag=speaking_rate_flag,
    )


@dataclass
class FilterResult:
    """Original rows retained and per-reason counts across all excluded rows."""

    metadata: pd.DataFrame
    total_rows: int
    exclusion_counts: dict[str, int]

    @property
    def retained_rows(self) -> int:
        return len(self.metadata)

    @property
    def excluded_rows(self) -> int:
        return self.total_rows - self.retained_rows


def _filter_clip(root: Path, raw_path: Any, sentence: str | None) -> AudioFileMetrics | str:
    """Measure a metadata reference or return the reason it could not be measured."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\0" in raw_path:
        return "invalid_path"
    relative = raw_path.replace("\\", "/")
    # Reject absolute, drive-relative, UNC and parent paths on every platform.
    if relative.startswith("/") or ":" in relative or ".." in relative.split("/"):
        return "unsafe_path"
    # Win32 may silently open a different file for names ending in spaces or dots.
    if root.drive and any(part.endswith((" ", ".")) for part in Path(relative).parts):
        return "invalid_path"
    try:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            return "unsafe_path"
        if not path.is_file():
            return "unreadable_audio"
        return audit_audio_file(path, sentence=sentence, reject_nonfinite=True)
    except _NonFiniteAudioError:
        return "nonfinite_audio"
    except FileNotFoundError:
        return "missing_audio"
    except (OSError, RuntimeError, ValueError):
        return "unreadable_audio"


def filter_metadata(
    metadata: pd.DataFrame,
    audio_dir: str | Path,
    *,
    max_silence: float | None = None,
    min_snr: float | None = None,
    exclude_clipped: bool = False,
    min_wps: float | None = None,
    max_wps: float | None = None,
) -> FilterResult:
    """Filter every referenced clip in input order using inclusive quality bounds.

    Silence is a ratio, SNR is in dB and speech rates are words per second.
    An unavailable required metric excludes the row. Each failed check counts
    once per row, so reason counts can sum to more than the excluded row count.
    """
    limits = (max_silence, min_snr, min_wps, max_wps)
    if not isinstance(exclude_clipped, bool):
        raise TypeError("exclude_clipped must be a boolean")
    if not exclude_clipped and all(value is None for value in limits):
        raise ValueError("Enable at least one filtering criterion")
    for value in limits:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
        ):
            raise ValueError("Thresholds must be finite numbers")
    if max_silence is not None and not 0 <= max_silence <= 1:
        raise ValueError("max_silence must be between 0 and 1")
    if any(rate is not None and rate < 0 for rate in (min_wps, max_wps)):
        raise ValueError("Speaking rates must be nonnegative")
    if min_wps is not None and max_wps is not None and min_wps > max_wps:
        raise ValueError("min_wps cannot exceed max_wps")

    root = Path(audio_dir).resolve()
    if not root.is_dir():
        raise ValueError("Expected an existing audio directory")
    working = adapt_metadata(metadata)
    paths = _column_series(working, "path")
    if paths is None:
        raise ValueError("Metadata must contain a path or audio_file column")
    sentences = _column_series(working, "sentence")

    kept: list[int] = []
    counts: Counter[str] = Counter()
    for position, raw_path in enumerate(paths):
        text = sentences.iloc[position] if sentences is not None else None
        clip = _filter_clip(root, raw_path, str(text) if pd.notna(text) else None)
        if isinstance(clip, str):
            counts[clip] += 1
            continue

        reasons = []
        if exclude_clipped and clip.is_clipped:
            reasons.append("clipped")
        if max_silence is not None:
            if not math.isfinite(clip.silence_ratio):
                reasons.append("silence_unavailable")
            elif clip.silence_ratio > max_silence:
                reasons.append("high_silence")
        if min_snr is not None:
            if clip.snr_db is None or not math.isfinite(clip.snr_db):
                reasons.append("snr_unavailable")
            elif clip.snr_db < min_snr:
                reasons.append("low_snr")
        if min_wps is not None or max_wps is not None:
            rate = clip.speaking_rate_wps
            if rate is None or not math.isfinite(rate):
                reasons.append("rate_unavailable")
            elif min_wps is not None and rate < min_wps:
                reasons.append("slow_speech")
            elif max_wps is not None and rate > max_wps:
                reasons.append("fast_speech")
        if reasons:
            counts.update(reasons)
        else:
            kept.append(position)

    # Positional selection preserves duplicate indices and the original schema.
    return FilterResult(metadata.iloc[kept].copy(), len(metadata), dict(counts))


def audit_audio_directory(
    audio_dir: str | Path,
    max_files: int = 200,
    silence_warn_ratio: float = 0.50,
    metadata: pd.DataFrame | None = None,
    slow_speaking_rate_wps: float = 1.0,
    fast_speaking_rate_wps: float = 4.0,
    snr_threshold_db: float = 20.0,
    clip_threshold: float = 0.99,
) -> AudioAuditResult:
    """Scan audio files in a directory and aggregate quality metrics."""
    directory = Path(audio_dir)
    all_audio_files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )
    audio_files = all_audio_files[:max_files]

    sentence_by_path: dict[str, str] = {}
    demographics_by_path: dict[str, tuple[str, str]] = {}
    adapted = adapt_metadata(metadata) if metadata is not None else None
    if adapted is not None:
        paths = _column_series(adapted, "path")
        sentences = _column_series(adapted, "sentence")
        genders = _column_series(adapted, "gender")
        accent_column = "accents" if "accents" in adapted.columns else "accent"
        accents = _column_series(adapted, accent_column)
    else:
        paths = sentences = genders = accents = None

    if paths is not None:
        for index, raw_path in paths.items():
            if pd.isna(raw_path):
                continue

            metadata_path = str(raw_path).replace("\\", "/").strip()
            filename = Path(metadata_path).name

            if sentences is not None:
                raw_sentence = sentences.loc[index]
                if not pd.isna(raw_sentence):
                    sentence = str(raw_sentence)
                    sentence_by_path[metadata_path] = sentence
                    sentence_by_path[filename] = sentence

            gender = genders.loc[index] if genders is not None else None
            accent = accents.loc[index] if accents is not None else None

            gender = (
                str(gender).strip()
                if gender is not None and not pd.isna(gender) and str(gender).strip()
                else "unspecified"
            )
            accent = (
                str(accent).strip()
                if accent is not None and not pd.isna(accent) and str(accent).strip()
                else "unspecified"
            )

            demographics_by_path[metadata_path] = (gender, accent)
            demographics_by_path[filename] = (gender, accent)

    metadata_paths: set[str] = set()

    if paths is not None:
        for raw_path in paths:
            if pd.isna(raw_path):
                continue

            metadata_path = str(raw_path).replace("\\", "/").strip()

            if metadata_path:
                metadata_paths.add(metadata_path)

    audio_paths = {
        file_path.relative_to(directory).as_posix()
        for file_path in all_audio_files
    }

    missing_paths = set()
    orphan_paths = set()

    if paths is not None:
        missing_paths = metadata_paths - audio_paths
        orphan_paths = audio_paths - metadata_paths

    missing_on_disk_clips = len(missing_paths)
    orphan_audio_files = len(orphan_paths)
    metrics: list[AudioFileMetrics] = []
    sample_rates: dict[int, int] = {}
    warnings: list[str] = []
    gender_duration_sec: dict[str, float] = {}
    accent_duration_sec: dict[str, float] = {}
    if missing_on_disk_clips > 0:
        warnings.append(
            f"{missing_on_disk_clips} metadata-referenced clip(s) are missing on disk."
        )

    if orphan_audio_files > 0:
        warnings.append(
            f"{orphan_audio_files} audio file(s) are not referenced in metadata."
        )

    for file_path in audio_files:
        try:
            relative_path = file_path.relative_to(directory).as_posix()
            sentence = sentence_by_path.get(relative_path, sentence_by_path.get(file_path.name))
            item = audit_audio_file(
                file_path,
                sentence=sentence,
                slow_speaking_rate_wps=slow_speaking_rate_wps,
                fast_speaking_rate_wps=fast_speaking_rate_wps,
                snr_threshold_db=snr_threshold_db,
                clip_threshold=clip_threshold,
            )
        except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive for corrupt files
            warnings.append(f"Failed to read {file_path.name}: {exc}")
            continue

        metrics.append(item)
        sample_rates[item.sample_rate] = sample_rates.get(item.sample_rate, 0) + 1

        demographics = demographics_by_path.get(
            relative_path, demographics_by_path.get(file_path.name)
        )

        if demographics is not None:
            gender, accent = demographics

            gender_duration_sec[gender] = (
                gender_duration_sec.get(gender, 0.0) + item.duration_sec
            )
            accent_duration_sec[accent] = (
                accent_duration_sec.get(accent, 0.0) + item.duration_sec
            )
    gender_duration_hours = {
        gender: round(duration / 3600, 6)
        for gender, duration in gender_duration_sec.items()
    }

    accent_duration_hours = {
        accent: round(duration / 3600, 6)
        for accent, duration in accent_duration_sec.items()
    }

    files_scanned = len(metrics)
    total_duration = round(sum(m.duration_sec for m in metrics), 2)
    avg_duration = round(total_duration / files_scanned, 2) if files_scanned > 0 else 0.0
    clipped_files = sum(1 for m in metrics if m.is_clipped)
    high_silence_files = sum(1 for m in metrics if m.silence_ratio >= silence_warn_ratio)
    noisy_files = sum(1 for m in metrics if m.snr_flag == "noisy")
    dc_offset_files = sum(1 for m in metrics if m.dc_offset > 0.01)

    if dc_offset_files > 0:
        warnings.append(
            f"{dc_offset_files} clip(s) have DC offset above 0.01."
        )
    if len(sample_rates) > 1:
        warnings.append(
            f"Inconsistent sample rates detected: {sorted(sample_rates.keys())}."
        )
    if clipped_files > 0:
        warnings.append(
            f"{clipped_files} clip(s) show amplitude clipping (>= {clip_threshold:.2f})."
        )
    if high_silence_files > 0:
        warnings.append(
            f"{high_silence_files} clip(s) contain >= {silence_warn_ratio:.0%} silence/dead air."
        )
    if noisy_files > 0:
        warnings.append(
            f"{noisy_files} clip(s) have estimated SNR below {snr_threshold_db:.1f} dB."
        )

    slow_files = sum(1 for item in metrics if item.speaking_rate_flag == "slow")
    fast_files = sum(1 for item in metrics if item.speaking_rate_flag == "fast")
    measured_rates = [item for item in metrics if item.speaking_rate_wps is not None]
    if slow_files:
        warnings.append(
            f"{slow_files} clip(s) have a slow speaking rate (< {slow_speaking_rate_wps:.1f} words/sec)."
        )
    if fast_files:
        warnings.append(
            f"{fast_files} clip(s) have a fast speaking rate (> {fast_speaking_rate_wps:.1f} words/sec)."
        )
    if metadata is not None and not measured_rates:
        warnings.append("Speaking rate unavailable: no audio files matched metadata sentences.")

    return AudioAuditResult(
        files_scanned=files_scanned,
        total_duration_sec=total_duration,
        avg_duration_sec=avg_duration,
        sample_rates=sample_rates,
        clipped_files=clipped_files,
        high_silence_files=high_silence_files,
        file_metrics=metrics,
        warnings=warnings,
	noisy_files=noisy_files,
	missing_on_disk_clips=missing_on_disk_clips,
	orphan_audio_files=orphan_audio_files,
	gender_duration_hours=gender_duration_hours,
	accent_duration_hours=accent_duration_hours,
    )


def generate_markdown_report(
    dataset_name: str,
    meta: MetadataAuditResult | None = None,
    audio: AudioAuditResult | None = None,
    license_name: str = "Verify on Mozilla Data Collective",
) -> str:
    """Render a clean Markdown audit report suitable for GitHub or dataset cards."""
    report = _report_data(dataset_name, meta, audio, license_name)

    lines: list[str] = [
        f"# MDC Dataset Audit Report: {dataset_name}",
        "",
        f"**Dataset License:** `{license_name}`",
        f"**License Status:** {report['license_status']}",
        f"**Attribution Notice:** {report['license_notice']}",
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
                f"- **Noisy Files (low SNR):** {audio.noisy_files}",
		f"- **Missing-on-Disk Clips:** {audio.missing_on_disk_clips}",
		f"- **Orphan Audio Files:** {audio.orphan_audio_files}",
                f"- **SNR Measured Clips:** {sum(m.snr_db is not None for m in audio.file_metrics)}",
                f"- **Speaking-Rate Measured Clips:** {sum(m.speaking_rate_wps is not None for m in audio.file_metrics)}",
                f"- **Slow Speaking-Rate Clips:** {sum(m.speaking_rate_flag == 'slow' for m in audio.file_metrics)}",
                f"- **Fast Speaking-Rate Clips:** {sum(m.speaking_rate_flag == 'fast' for m in audio.file_metrics)}",
                "",
            ]
        )
        if audio.gender_duration_hours or audio.accent_duration_hours:
            lines.extend(
                [
                    "### Duration-Weighted Demographic Balance",
                    "",
                    "**Audio Hours by Gender:**",
                    *[
                        f"- **{gender}:** {hours:.4f} hours"
                        for gender, hours in audio.gender_duration_hours.items()
                    ],
                    "",
                    "**Audio Hours by Accent:**",
                    *[
                        f"- **{accent}:** {hours:.4f} hours"
                        for accent, hours in audio.accent_duration_hours.items()
                    ],
                    "",
                ]
            )

    all_warnings = report["warnings"]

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



def _report_data(
    dataset_name: str,
    meta: MetadataAuditResult | None,
    audio: AudioAuditResult | None,
    license_name: str,
) -> dict[str, Any]:
    """Build the shared, JSON-serializable representation of an audit."""
    warnings = []
    if meta is not None:
        warnings.extend(meta.warnings)
    if audio is not None:
        warnings.extend(audio.warnings)

    license_info = _license_info(license_name)

    if license_info["license_status"] == "unverified":
        warnings.append(
            f"Unverified dataset license: '{license_name}'. "
            "Verify the license and its terms on Mozilla Data Collective."
        )

    return {
        "dataset_name": dataset_name,
        "license": license_name,
        **license_info,
        "metadata": asdict(meta) if meta is not None else None,
        "audio": asdict(audio) if audio is not None else None,
        "warnings": warnings,
    }

def generate_json_report(
    dataset_name: str,
    meta: MetadataAuditResult | None = None,
    audio: AudioAuditResult | None = None,
    license_name: str = "Verify on Mozilla Data Collective",
) -> str:
    """Render an audit as structured JSON."""
    return json.dumps(
        _report_data(dataset_name, meta, audio, license_name),
        indent=2,
        ensure_ascii=False,
    )


def generate_csv_report(
    dataset_name: str,
    meta: MetadataAuditResult | None = None,
    audio: AudioAuditResult | None = None,
    license_name: str = "Verify on Mozilla Data Collective",
) -> str:
    """Render an audit as a normalized two-column metric/value CSV."""
    report = _report_data(dataset_name, meta, audio, license_name)
    rows = [
        ("dataset", "name", dataset_name),
        ("dataset", "license", license_name),
        ("dataset", "license_id", report["license_id"]),
        ("dataset", "license_status", report["license_status"]),
        ("dataset", "license_notice", report["license_notice"]),
    ]
    def add_values(section: str, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, ensure_ascii=False)
            else:
                rendered = "" if value is None else str(value)
            rows.append((section, key, rendered))

    if meta is not None:
        add_values("metadata", asdict(meta))
    if audio is not None:
        audio_values = asdict(audio)
        file_metrics = audio_values.pop("file_metrics")
        add_values("audio", audio_values)
        for index, metrics in enumerate(file_metrics, start=1):
            add_values(f"audio_file_{index}", metrics)
    for index, warning in enumerate(report["warnings"], start=1):
        rows.append(("warning", str(index), warning))

    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("section", "metric", "value"))
    writer.writerows(rows)
    return output.getvalue()


def _html_escape(value: Any) -> str:
    """Escape a value for safe inclusion in HTML text or attributes."""
    if value is None:
        return "N/A"
    return html.escape(str(value), quote=True)

def _html_distribution_table(
    mapping: dict[Any, int | float],
    label: str,
    value_label: str = "Clips",
) -> str:
    """Render a distribution mapping as a small HTML table."""
    if not mapping:
        return '<p class="muted">Not available.</p>'

    total = sum(mapping.values()) or 1
    rows = []

    for key, value in mapping.items():
        pct = 100.0 * value / total
        display_value = f"{value:.4f}" if isinstance(value, float) else str(value)

        rows.append(
            "<tr>"
            f"<td>{_html_escape(key)}</td>"
            f'<td class="num">{_html_escape(display_value)}</td>'
            f'<td class="num">{pct:.1f}%</td>'
            f'<td><span class="bar" style="width:{pct:.1f}%"></span></td>'
            "</tr>"
        )

    return (
        '<table class="data">'
        f"<caption>{_html_escape(label)}</caption>"
        f"<thead><tr><th>Value</th><th>{_html_escape(value_label)}</th>"
        "<th>Share</th><th></th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody>"
        "</table>"
    )


def _html_metric_rows(rows: list[tuple[str, Any]]) -> str:
    return "".join(
        f'<tr><th>{_html_escape(label)}</th><td class="num">{_html_escape(value)}</td></tr>'
        for label, value in rows
    )


def _html_file_metrics_table(audio: AudioAuditResult) -> str:
    if not audio.file_metrics:
        return ""
    headers = [
        "Filename",
        "Duration (s)",
        "Sample Rate (Hz)",
        "Channels",
        "RMS (dB)",
        "Peak",
        "Clipped",
        "Silence Ratio",
        "SNR (dB)",
        "Speaking Rate (wps)",
    ]
    head = "".join(f"<th>{_html_escape(h)}</th>" for h in headers)
    body = []
    for m in audio.file_metrics:
        cells = [
            m.filename,
            m.duration_sec,
            m.sample_rate,
            m.channels,
            m.rms_db,
            m.peak_amplitude,
            "Yes" if m.is_clipped else "No",
            m.silence_ratio,
            m.snr_db if m.snr_db is not None else "N/A",
            m.speaking_rate_wps if m.speaking_rate_wps is not None else "N/A",
        ]
        body.append(
            "<tr>" + "".join(f'<td class="num">{_html_escape(c)}</td>' for c in cells) + "</tr>"
        )
    return (
        '<h3>Per-Clip Audio Metrics</h3>'
        '<div class="table-wrap">'
        f'<table class="data"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table>"
        "</div>"
    )


_HTML_STYLE = """
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2rem 1rem;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: #f4f6fa; color: #1f2937; line-height: 1.5;
}
main.report { max-width: 960px; margin: 0 auto; background: #fff;
  border-radius: 12px; padding: 2rem; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }
header.report-header { border-bottom: 2px solid #e5e7eb; padding-bottom: 1rem; margin-bottom: 1.5rem; }
header.report-header h1 { margin: 0 0 0.25rem; font-size: 1.6rem; color: #111827; }
header.report-header .dataset-name { margin: 0; font-size: 1.15rem; font-weight: 600; }
header.report-header .license { margin: 0.5rem 0 0; color: #4b5563; }
section { margin-bottom: 2rem; }
h2 { font-size: 1.25rem; border-left: 4px solid #4f46e5; padding-left: 0.6rem; margin: 1.5rem 0 0.75rem; }
h3 { font-size: 1.05rem; margin: 1.25rem 0 0.5rem; color: #374151; }
code { background: #eef2ff; padding: 0.1rem 0.35rem; border-radius: 4px; }
table.data { width: 100%; border-collapse: collapse; margin: 0.5rem 0 1rem; font-size: 0.92rem; }
table.data caption { text-align: left; font-weight: 600; padding: 0.35rem 0; color: #374151; }
table.data th, table.data td { border: 1px solid #e5e7eb; padding: 0.4rem 0.6rem; text-align: left; }
table.data thead th { background: #f9fafb; }
table.data td.num, table.data th + td.num { text-align: right; white-space: nowrap; }
.table-wrap { overflow-x: auto; }
.bar { display: inline-block; height: 0.7rem; background: #4f46e5; border-radius: 3px; min-width: 1px; }
.warnings { list-style: none; padding: 0; margin: 0; }
.warnings li { background: #fff7ed; border-left: 4px solid #f97316;
  padding: 0.6rem 0.8rem; margin-bottom: 0.5rem; border-radius: 4px; }
.success { background: #ecfdf5; border-left: 4px solid #10b981;
  padding: 0.6rem 0.8rem; border-radius: 4px; }
.muted { color: #6b7280; }
footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #e5e7eb;
  font-size: 0.8rem; color: #6b7280; }
@media print {
  body { background: #fff; padding: 0; }
  main.report { box-shadow: none; padding: 0; max-width: none; }
}
"""


def generate_html_report(
    dataset_name: str,
    meta: MetadataAuditResult | None = None,
    audio: AudioAuditResult | None = None,
    license_name: str = "Verify on Mozilla Data Collective",
) -> str:
    """Render a clean, styled, self-contained HTML audit report.

    The output has no external assets (CSS is inlined) and escapes all
    dataset-provided values so they can be embedded safely.
    """
    data = _report_data(dataset_name, meta, audio, license_name)
    safe_name = _html_escape(dataset_name)
    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>MDC Audit Report: {safe_name}</title>",
        f"<style>{_HTML_STYLE}</style>",
        "</head>",
        "<body>",
        '<main class="report">',
        '<header class="report-header">',
        "<h1>MDC Dataset Audit Report</h1>",
        f'<p class="dataset-name">{safe_name}</p>',
        f'<p class="license">Dataset License: <code>{_html_escape(license_name)}</code></p>',
        f'<p>License Status: {_html_escape(data["license_status"])}</p>',
        f'<p>Attribution Notice: {_html_escape(data["license_notice"])}</p>',
        "</header>",
    ]

    parts.append('<section id="metadata">')
    parts.append("<h2>1. Metadata &amp; Demographic Balance</h2>")
    if meta is not None:
        missing = ", ".join(f"{k}: {v}" for k, v in meta.missing_values.items()) or "None"
        parts.append(
            '<table class="data"><tbody>'
            + _html_metric_rows(
                [
                    ("Total Clips", meta.total_clips),
                    ("Unique Speakers", meta.unique_speakers),
                    (
                        "Avg. Sentence Length (words)",
                        meta.avg_sentence_words,
                    ),
                    ("Missing Values", missing),
                ]
            )
            + "</tbody></table>"
        )
        parts.append("<h3>Gender Distribution</h3>")
        parts.append(_html_distribution_table(meta.gender_distribution, "Gender Distribution"))
        parts.append("<h3>Age Distribution</h3>")
        parts.append(_html_distribution_table(meta.age_distribution, "Age Distribution"))
        parts.append("<h3>Top Accents</h3>")
        parts.append(_html_distribution_table(meta.accent_distribution, "Top Accents"))
    else:
        parts.append('<p class="muted">No metadata was provided for this audit.</p>')
    parts.append("</section>")

    parts.append('<section id="audio">')
    parts.append("<h2>2. Audio Health</h2>")
    if audio is not None:
        sample_rates = ", ".join(
            f"{rate} Hz x {count}" for rate, count in sorted(audio.sample_rates.items())
        ) or "N/A"
        parts.append(
            '<table class="data"><tbody>'
            + _html_metric_rows(
                [
                    ("Files Scanned", audio.files_scanned),
                    ("Total Duration (s)", audio.total_duration_sec),
                    ("Avg. Duration (s/clip)", audio.avg_duration_sec),
                    ("Sample Rates", sample_rates),
                    ("Clipped Files", audio.clipped_files),
                    ("High-Silence Files", audio.high_silence_files),
                    ("Noisy Files (low SNR)", audio.noisy_files),
		    (
			"Missing-on-Disk Clips",
			audio.missing_on_disk_clips,
		    ),
		    (
			"Orphan Audio Files",
			audio.orphan_audio_files,
		    ),
                    (
                        "SNR Measured Clips",
                        sum(m.snr_db is not None for m in audio.file_metrics),
                    ),
                    (
                        "Speaking-Rate Measured Clips",
                        sum(m.speaking_rate_wps is not None for m in audio.file_metrics),
                    ),
                    (
                        "Slow Speaking-Rate Clips",
                        sum(m.speaking_rate_flag == "slow" for m in audio.file_metrics),
                    ),
                    (
                        "Fast Speaking-Rate Clips",
                        sum(m.speaking_rate_flag == "fast" for m in audio.file_metrics),
                    ),
                ]
            )
            + "</tbody></table>"
        )
        if audio.gender_duration_hours or audio.accent_duration_hours:
            parts.append("<h3>Duration-Weighted Demographic Balance</h3>")

            if audio.gender_duration_hours:
                parts.append("<h4>Audio Hours by Gender</h4>")
                parts.append(
                    _html_distribution_table(
                        audio.gender_duration_hours,
                        "Audio Hours by Gender",
			value_label = 'Hours'
                    )
                )

            if audio.accent_duration_hours:
                parts.append("<h4>Audio Hours by Accent</h4>")
                parts.append(
                    _html_distribution_table(
                        audio.accent_duration_hours,
                        "Audio Hours by Accent",
			value_label = "Hours",
                    )
                )

        parts.append(_html_file_metrics_table(audio))
    else:
        parts.append('<p class="muted">No audio was scanned for this audit.</p>')
    parts.append("</section>")

    parts.append('<section id="warnings">')
    parts.append("<h2>3. Warnings &amp; Action Items</h2>")
    warnings = data["warnings"]
    if warnings:
        items = "".join(f"<li>{_html_escape(w)}</li>" for w in warnings)
        parts.append(f'<ul class="warnings">{items}</ul>')
    else:
        parts.append(
            '<p class="success">No major quality or balance warnings detected.</p>'
        )
    parts.append("</section>")

    parts.extend(
        [
            '<footer>Generated by MDC Dataset Quality &amp; Bias Auditor (mdc-audit).</footer>',
            "</main>",
            "</body>",
            "</html>",
        ]
    )
    return "\n".join(parts) + "\n"


@dataclass
class LanguageAuditResult:
    """Audit results for one language dataset in a batch."""

    language: str
    metadata: MetadataAuditResult
    audio: AudioAuditResult


@dataclass
class BatchAuditResult:
    """Combined audit results across language datasets."""

    languages: list[LanguageAuditResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def run_batch_audit(
    parent_dir: str | Path,
    max_files: int = 200,
    snr_threshold_db: float = 20.0,
) -> BatchAuditResult:
    """Audit every language dataset directly inside a parent directory."""
    parent = Path(parent_dir)
    if not parent.is_dir():
        raise ValueError(f"Batch parent directory does not exist: {parent}")

    result = BatchAuditResult()
    for language_dir in sorted(path for path in parent.iterdir() if path.is_dir()):
        metadata_path = language_dir / "validated.tsv"
        clips_dir = language_dir / "clips"
        if not metadata_path.is_file() or not clips_dir.is_dir():
            result.warnings.append(
                f"Skipped '{language_dir.name}': expected validated.tsv and clips/."
            )
            continue
        try:
            metadata_df = load_metadata_tsv(metadata_path)
            language_result = LanguageAuditResult(
                language=language_dir.name,
                metadata=audit_metadata(metadata_df),
                audio=audit_audio_directory(
                    clips_dir,
                    max_files=max_files,
                    metadata=metadata_df,
                    snr_threshold_db=snr_threshold_db,
                ),
            )
        except (OSError, ValueError) as exc:
            result.warnings.append(f"Skipped '{language_dir.name}': {exc}")
            continue
        result.languages.append(language_result)

    if not result.languages and not result.warnings:
        result.warnings.append("No language datasets found in the parent directory.")
    return result


_BATCH_COLUMNS = (
    "language",
    "total_clips",
    "unique_speakers",
    "files_scanned",
    "total_duration_sec",
    "avg_duration_sec",
    "clipped_files",
    "high_silence_files",
    "noisy_files",
    "warnings",
)


def _batch_row(item: LanguageAuditResult) -> dict[str, Any]:
    return {
        "language": item.language,
        "total_clips": item.metadata.total_clips,
        "unique_speakers": item.metadata.unique_speakers,
        "files_scanned": item.audio.files_scanned,
        "total_duration_sec": item.audio.total_duration_sec,
        "avg_duration_sec": item.audio.avg_duration_sec,
        "clipped_files": item.audio.clipped_files,
        "high_silence_files": item.audio.high_silence_files,
        "noisy_files": item.audio.noisy_files,
        "warnings": len(item.metadata.warnings) + len(item.audio.warnings),
    }


def generate_batch_markdown_report(result: BatchAuditResult) -> str:
    """Render a combined cross-language summary as a Markdown table."""
    lines = [
        "# MDC Batch Audit Report",
        "",
        "| " + " | ".join(_BATCH_COLUMNS) + " |",
        "| " + " | ".join("---" for _ in _BATCH_COLUMNS) + " |",
    ]
    for item in result.languages:
        row = _batch_row(item)
        cells = ["" if row[column] is None else str(row[column]) for column in _BATCH_COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## Warnings", ""])
    if result.warnings:
        lines.extend(f"- {warning}" for warning in result.warnings)
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def generate_batch_csv_report(result: BatchAuditResult) -> str:
    """Render a combined cross-language summary as CSV."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_BATCH_COLUMNS)
    writer.writeheader()
    for item in result.languages:
        writer.writerow(_batch_row(item))
    return output.getvalue()


# --- Spectrogram & frequency-cutoff inspector (Issue #50) ---
# The implementation lives in mdc_audit.spectrum; it is exposed here through thin
# wrappers so the helpers can be imported from mdc_audit.auditor as requested.


def compute_log_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = 2048,
    hop_length: int | None = None,
    top_db: float = 80.0,
) -> spectrum.SpectrogramData:
    """Compute a log-magnitude STFT spectrogram (dB relative to the peak) with librosa."""
    return spectrum.compute_log_spectrogram(
        audio, sample_rate, n_fft=n_fft, hop_length=hop_length, top_db=top_db
    )


def estimate_frequency_cutoff(
    spectrogram: spectrum.SpectrogramData,
) -> spectrum.CutoffEstimate:
    """Estimate a sharp high-frequency rolloff and flag low-bandwidth (upsampled) audio."""
    return spectrum.estimate_frequency_cutoff(spectrogram)


def inspect_audio_clip(
    file_path: str | Path,
    max_seconds: float = 30.0,
    n_fft: int = 2048,
) -> spectrum.ClipInspection:
    """Inspect one clip's spectrogram and frequency cutoff; bad files return an error status."""
    return spectrum.inspect_audio_clip(file_path, max_seconds=max_seconds, n_fft=n_fft)
