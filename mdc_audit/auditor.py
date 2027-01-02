"""Core deterministic auditing logic for Mozilla Data Collective speech datasets."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations
from numbers import Real
from pathlib import Path, PurePosixPath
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


@dataclass
class SpeakerLeakagePair:
    """Overlap details between two dataset splits."""

    split_a: str
    split_b: str
    overlapping_speakers: list[str]
    affected_clips: dict[str, int]
    total_affected_clips: int


@dataclass
class SpeakerLeakageResult:
    """Summary of speaker (client_id) overlap across dataset splits."""

    mode: str
    splits_checked: list[str]
    overlapping_speakers: list[str]
    affected_clips_by_split: dict[str, int]
    total_affected_clips: int
    pair_overlaps: list[SpeakerLeakagePair] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SentenceLeakagePair:
    """Sentence overlap details between two dataset splits."""

    split_a: str
    split_b: str
    overlapping_sentence_count: int
    sample_leaked_sentences: list[str]
    affected_clips: dict[str, int]
    total_affected_clips: int


@dataclass
class SentenceLeakageResult:
    """Summary of normalized sentence overlap across dataset splits."""

    mode: str
    splits_checked: list[str]
    overlapping_sentence_count: int
    sample_leaked_sentences: list[str]
    affected_clips_by_split: dict[str, int]
    total_affected_clips: int
    pair_overlaps: list[SentenceLeakagePair] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class DemographicCoverageResult:
    """Summary of demographic and accent coverage gaps across dataset splits."""

    splits_checked: list[str]
    missing_by_split: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    low_count_slices: dict[str, dict[str, dict[str, int]]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class TranscriptHygieneResult:
    """Counts of transcript hygiene issues detected in metadata sentences."""

    empty_or_whitespace: int = 0
    unexpanded_digits: int = 0
    urls_or_html: int = 0
    non_printable_chars: int = 0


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
    speaker_leakage: SpeakerLeakageResult | None = None
    sentence_leakage: SentenceLeakageResult | None = None
    demographic_coverage: DemographicCoverageResult | None = None
    transcript_hygiene: TranscriptHygieneResult | None = None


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
    leading_silence_sec: float = 0.0
    trailing_silence_sec: float = 0.0
    edge_silence_flag: bool = False
    audio_format: str | None = None
    audio_subtype: str | None = None
    relative_path: str | None = None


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
    unreadable_files: list[str] = field(default_factory=list)
    channel_counts: dict[int, int] = field(default_factory=dict)
    audio_formats: dict[str, int] = field(default_factory=dict)
    audio_subtypes: dict[str, int] = field(default_factory=dict)


def adapt_metadata(df: pd.DataFrame, *, include_hugging_face: bool = True) -> pd.DataFrame:
    """Normalize supported MDC metadata schemas into the canonical column names.

    Existing canonical columns (``path`` and ``sentence``) always take precedence,
    so validated.tsv files from Common Voice and previously adapted frames are
    returned with the same values. The Spontaneous Speech schema stores the clip
    filename in ``audio_file`` and the transcript in ``transcription``; those are
    copied to ``path`` and ``sentence`` while all original columns are preserved.
    For flat Hugging Face metadata, file_name and text fill only columns
    still absent after those aliases. Existing nulls are never backfilled.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Metadata must be a pandas DataFrame")
    adapted = df.copy()
    aliases = SPONTANEOUS_SPEECH_FIELD_MAP
    if include_hugging_face and detect_metadata_schema(df) == "hugging_face":
        aliases = {
            "audio_file" if "audio_file" in df else "file_name": "path",
            "transcription" if "transcription" in df else "text": "sentence",
        }
    for source, target in aliases.items():
        if target not in adapted.columns and source in adapted.columns:
            adapted[target] = _column_series(df, source)
    return adapted


def detect_metadata_schema(df: pd.DataFrame) -> str:
    """Identify the metadata layout without modifying the frame."""
    columns = set(df.columns)
    if {"path", "sentence"}.issubset(columns):
        return "common_voice"
    if {"audio_file", "transcription"}.issubset(columns):
        return "spontaneous_speech"
    if "file_name" in columns and {"text", "transcription"} & columns:
        # Only flat external references qualify. Never stringify embedded audio.
        names = _column_series(df, "file_name")
        if all(isinstance(name, str) for name in names.dropna()):
            return "hugging_face"
    if {"audio_file", "transcription"} & columns:
        return "spontaneous_speech_partial"
    return "unknown"


def _read_metadata_csv(path: Path) -> pd.DataFrame:
    """Keep AudioFolder fields literal. Only zero-length fields denote missing values."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        # Skip only physical blank lines before the header, never quoted fields.
        start = skipped = 0
        while (line := stream.readline()) and line.isspace():
            skipped += 1
            start = stream.tell()
        stream.seek(start)
        reader = csv.reader(stream, strict=True)
        try:
            header = next(reader, [])
            columns = set(header)
            if "file_name" not in columns or not columns.intersection({"text", "transcription"}):
                # Preserve the existing inference rules for other CSV schemas.
                stream.seek(0)
                return pd.read_csv(stream, low_memory=False)
            if len(columns) != len(header) or any(not c.strip() or "\0" in c for c in header):
                raise ValueError("Invalid or duplicate CSV column names")
            rows = []
            for row in reader:
                if len(row) != len(header) or any("\0" in field for field in row):
                    raise ValueError(f"Malformed CSV record ending at line {skipped + reader.line_num}")
                rows.append([value if value else None for value in row])
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV at line {skipped + reader.line_num}: {exc}") from exc
    return pd.DataFrame(rows, columns=header, dtype=object)


def _read_metadata_parquet(path: Path) -> pd.DataFrame:
    """Read one local metadata file without converting nullable integer IDs to floats."""
    if not path.is_file():
        raise ValueError(f"Expected a local Parquet file: {path}")
    try:
        frame = pd.read_parquet(path, engine="pyarrow", dtype_backend="numpy_nullable")
    except ImportError as exc:
        raise ValueError("Parquet requires PyArrow. Run python -m pip install pyarrow") from exc
    except (OSError, ValueError, TypeError, NotImplementedError) as exc:
        raise ValueError(f"Cannot read Parquet metadata: {exc}") from exc

    adapted = adapt_metadata(frame)
    error = (
        "Expected flat Parquet metadata with file_name and text or transcription, "
        "or path and sentence. Embedded audio cannot replace external file references."
    )
    if not frame.columns.is_unique or not {"path", "sentence"}.issubset(adapted):
        raise ValueError(error)
    paths = adapted["path"].dropna()
    if not all(isinstance(value, str) for value in paths):
        raise ValueError(error)
    if not all(isinstance(value, str) for value in adapted["sentence"].dropna()):
        raise ValueError(error)
    if "audio" in frame and frame["audio"].notna().any() and not any(p.strip() for p in paths):
        raise ValueError(error)
    return adapted


def load_metadata_tsv(path: str | Path) -> pd.DataFrame:
    """Load and normalize local TSV, CSV or flat Parquet speech metadata."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return _read_metadata_parquet(file_path)
    if suffix == ".csv":
        return adapt_metadata(_read_metadata_csv(file_path))
    sep = "\t" if suffix == ".tsv" else ","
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
    series = series.astype("string").fillna("unspecified").str.strip()
    series = series.replace("", "unspecified")
    counts = series.value_counts().head(top_n)
    return {str(k): int(v) for k, v in counts.items()}


def _unicode_script_name(character: str) -> str | None:
    """Return a best-effort Unicode script name for a letter."""
    if not unicodedata.category(character).startswith("L"):
        return None

    name = unicodedata.name(character, "")
    if not name:
        return None

    tokens = name.split()
    markers = {
        "LETTER", "SYLLABLE", "IDEOGRAPH", "CHARACTER",
        "RADICAL", "VOWEL", "CONSONANT", "SIGN", "SYLLABICS",
    }

    marker_index = next(
        (index for index, token in enumerate(tokens) if token in markers or token.startswith("IDEOGRAPH-")),
        None,
    )
    if marker_index is None:
        return None

    modifiers = {
        "CAPITAL", "SMALL", "MODIFIER", "FINAL",
        "INITIAL", "MEDIAL", "ISOLATED",
    }
    script_tokens = [
        token for token in tokens[:marker_index]
        if token not in modifiers
    ]
    if not script_tokens:
        return None

    # Normalize the CJK ideograph family into one script label.
    if script_tokens[:2] == ["CJK", "UNIFIED"]:
        return "CJK"

    return " ".join(script_tokens)


def analyze_unicode_scripts(sentences: list[str | None]) -> dict[str, Any]:
    """Summarize Unicode scripts and identify mixed-script and outlier sentences.

    Script identification uses Unicode character names and is deterministic.
    Only Unicode letters contribute to script counts.
    """
    sentence_results: list[dict[str, Any]] = []
    corpus_counts: Counter[str] = Counter()

    for index, sentence in enumerate(sentences):
        counts: Counter[str] = Counter()

        if isinstance(sentence, str):
            for character in sentence:
                script = _unicode_script_name(character)
                if script is not None:
                    counts[script] += 1

        corpus_counts.update(counts)
        highest = max(counts.values(), default=0)
        dominant = sorted(
            script for script, count in counts.items()
            if count == highest and highest > 0
        )

        sentence_results.append({
            "index": index,
            "script_counts": dict(sorted(counts.items())),
            "dominant_scripts": dominant,
            "mixed_script": len(counts) > 1,
        })

    corpus_highest = max(corpus_counts.values(), default=0)
    corpus_dominant = sorted(
        script for script, count in corpus_counts.items()
        if count == corpus_highest and corpus_highest > 0
    )

    mixed_indices = [
        item["index"] for item in sentence_results if item["mixed_script"]
    ]
    unexpected_indices = [
        item["index"]
        for item in sentence_results
        if item["dominant_scripts"]
        and not set(item["dominant_scripts"]).intersection(corpus_dominant)
    ]

    return {
        "sentences": sentence_results,
        "script_counts": dict(sorted(corpus_counts.items())),
        "dominant_scripts": corpus_dominant,
        "mixed_script_sentences": mixed_indices,
        "unexpected_script_sentences": unexpected_indices,
    }


def _coerce_speaker_table(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    """Load a metadata table from path or adapt an existing DataFrame."""
    if isinstance(source, (str, Path)):
        return load_metadata_tsv(source)
    return adapt_metadata(source)


def _normalized_non_empty_series(df: pd.DataFrame, column: str) -> pd.Series | None:
    """Return stripped non-empty string values for a column, or None if missing."""
    series = _column_series(df, column)
    if series is None:
        return None
    cleaned = series.dropna().astype(str).str.strip()
    return cleaned[cleaned != ""]


def check_speaker_leakage(
    primary: pd.DataFrame | str | Path,
    secondary: pd.DataFrame | str | Path | None = None,
    *,
    split_column: str = "split",
    speaker_column: str = "client_id",
    primary_name: str = "primary",
    secondary_name: str = "secondary",
) -> SpeakerLeakageResult:
    """Detect overlapping ``client_id`` speakers across splits or two metadata TSVs.

    When ``secondary`` is provided, compares ``primary`` and ``secondary`` directly.
    Otherwise, groups ``primary`` by ``split_column`` (e.g. train/dev/test) and
    checks every pair of splits for shared ``speaker_column`` values.
    """
    primary_df = _coerce_speaker_table(primary)

    if secondary is not None:
        secondary_df = _coerce_speaker_table(secondary)
        speakers_a = _normalized_non_empty_series(primary_df, speaker_column)
        speakers_b = _normalized_non_empty_series(secondary_df, speaker_column)
        if speakers_a is None or speakers_b is None:
            return SpeakerLeakageResult(
                mode="two_tables",
                splits_checked=[primary_name, secondary_name],
                overlapping_speakers=[],
                affected_clips_by_split={primary_name: 0, secondary_name: 0},
                total_affected_clips=0,
            )

        overlap = sorted(set(speakers_a) & set(speakers_b))
        overlap_set = set(overlap)
        count_a = int(speakers_a.isin(overlap_set).sum())
        count_b = int(speakers_b.isin(overlap_set).sum())
        total_affected = count_a + count_b

        pair_overlaps: list[SpeakerLeakagePair] = []
        warnings: list[str] = []
        if overlap:
            pair_overlaps.append(
                SpeakerLeakagePair(
                    split_a=primary_name,
                    split_b=secondary_name,
                    overlapping_speakers=overlap,
                    affected_clips={primary_name: count_a, secondary_name: count_b},
                    total_affected_clips=total_affected,
                )
            )
            warnings.append(
                f"Speaker leakage: {len(overlap)} overlapping {speaker_column}(s) "
                f"between '{primary_name}' and '{secondary_name}' affecting "
                f"{total_affected} clip(s) ({primary_name}: {count_a}, "
                f"{secondary_name}: {count_b})."
            )

        return SpeakerLeakageResult(
            mode="two_tables",
            splits_checked=[primary_name, secondary_name],
            overlapping_speakers=overlap,
            affected_clips_by_split={primary_name: count_a, secondary_name: count_b},
            total_affected_clips=total_affected,
            pair_overlaps=pair_overlaps,
            warnings=warnings,
        )

    split_series = _normalized_non_empty_series(primary_df, split_column)
    speaker_series = _normalized_non_empty_series(primary_df, speaker_column)
    if split_series is None or speaker_series is None:
        return SpeakerLeakageResult(
            mode="split_column",
            splits_checked=[],
            overlapping_speakers=[],
            affected_clips_by_split={},
            total_affected_clips=0,
        )

    valid_idx = split_series.index.intersection(speaker_series.index)
    if valid_idx.empty:
        return SpeakerLeakageResult(
            mode="split_column",
            splits_checked=[],
            overlapping_speakers=[],
            affected_clips_by_split={},
            total_affected_clips=0,
        )

    scoped = pd.DataFrame(
        {
            "split": split_series.loc[valid_idx],
            "speaker": speaker_series.loc[valid_idx],
        }
    )
    splits = list(dict.fromkeys(scoped["split"].tolist()))
    if len(splits) < 2:
        return SpeakerLeakageResult(
            mode="split_column",
            splits_checked=splits,
            overlapping_speakers=[],
            affected_clips_by_split={s: 0 for s in splits},
            total_affected_clips=0,
        )

    speakers_by_split: dict[str, pd.Series] = {
        split_name: scoped.loc[scoped["split"] == split_name, "speaker"]
        for split_name in splits
    }

    pair_overlaps = []
    warnings = []
    all_overlapping: set[str] = set()

    for split_a, split_b in combinations(splits, 2):
        series_a = speakers_by_split[split_a]
        series_b = speakers_by_split[split_b]
        overlap = sorted(set(series_a) & set(series_b))
        if not overlap:
            continue
        overlap_set = set(overlap)
        all_overlapping.update(overlap_set)
        count_a = int(series_a.isin(overlap_set).sum())
        count_b = int(series_b.isin(overlap_set).sum())
        pair_total = count_a + count_b
        pair_overlaps.append(
            SpeakerLeakagePair(
                split_a=split_a,
                split_b=split_b,
                overlapping_speakers=overlap,
                affected_clips={split_a: count_a, split_b: count_b},
                total_affected_clips=pair_total,
            )
        )
        warnings.append(
            f"Speaker leakage: {len(overlap)} overlapping {speaker_column}(s) "
            f"between '{split_a}' and '{split_b}' affecting {pair_total} clip(s) "
            f"({split_a}: {count_a}, {split_b}: {count_b})."
        )

    affected_clips_by_split = {
        split_name: int(series.isin(all_overlapping).sum()) if all_overlapping else 0
        for split_name, series in speakers_by_split.items()
    }
    total_affected = sum(affected_clips_by_split.values())

    return SpeakerLeakageResult(
        mode="split_column",
        splits_checked=splits,
        overlapping_speakers=sorted(all_overlapping),
        affected_clips_by_split=affected_clips_by_split,
        total_affected_clips=total_affected,
        pair_overlaps=pair_overlaps,
        warnings=warnings,
    )


def _normalize_sentence_for_leakage(text: str) -> str:
    """Lowercase, strip Unicode punctuation, and collapse whitespace."""
    no_punct = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch
        for ch in text.lower()
    )
    return " ".join(no_punct.split())


def check_sentence_leakage(
    primary: pd.DataFrame | str | Path,
    secondary: pd.DataFrame | str | Path | None = None,
    *,
    split_column: str = "split",
    sentence_column: str = "sentence",
    primary_name: str = "primary",
    secondary_name: str = "secondary",
    max_samples: int = 5,
) -> SentenceLeakageResult:
    """Detect overlapping normalized sentences across splits or two metadata TSVs."""
    primary_df = _coerce_speaker_table(primary)

    if secondary is not None:
        secondary_df = _coerce_speaker_table(secondary)
        sent_a = _normalized_non_empty_series(primary_df, sentence_column)
        sent_b = _normalized_non_empty_series(secondary_df, sentence_column)
        if sent_a is None or sent_b is None:
            return SentenceLeakageResult(
                mode="two_tables",
                splits_checked=[primary_name, secondary_name],
                overlapping_sentence_count=0,
                sample_leaked_sentences=[],
                affected_clips_by_split={primary_name: 0, secondary_name: 0},
                total_affected_clips=0,
            )

        norm_a = sent_a.map(_normalize_sentence_for_leakage)
        norm_a = norm_a[norm_a != ""]
        norm_b = sent_b.map(_normalize_sentence_for_leakage)
        norm_b = norm_b[norm_b != ""]

        overlap = sorted(set(norm_a) & set(norm_b))
        overlap_set = set(overlap)
        count_a = int(norm_a.isin(overlap_set).sum())
        count_b = int(norm_b.isin(overlap_set).sum())
        total_affected = count_a + count_b
        samples = overlap[:max_samples]

        pair_overlaps: list[SentenceLeakagePair] = []
        warnings: list[str] = []
        if overlap:
            pair_overlaps.append(
                SentenceLeakagePair(
                    split_a=primary_name,
                    split_b=secondary_name,
                    overlapping_sentence_count=len(overlap),
                    sample_leaked_sentences=samples,
                    affected_clips={primary_name: count_a, secondary_name: count_b},
                    total_affected_clips=total_affected,
                )
            )
            warnings.append(
                f"Sentence leakage: {len(overlap)} overlapping normalized sentence(s) "
                f"between '{primary_name}' and '{secondary_name}' affecting "
                f"{total_affected} clip(s) ({primary_name}: {count_a}, "
                f"{secondary_name}: {count_b})."
            )

        return SentenceLeakageResult(
            mode="two_tables",
            splits_checked=[primary_name, secondary_name],
            overlapping_sentence_count=len(overlap),
            sample_leaked_sentences=samples,
            affected_clips_by_split={primary_name: count_a, secondary_name: count_b},
            total_affected_clips=total_affected,
            pair_overlaps=pair_overlaps,
            warnings=warnings,
        )

    split_series = _normalized_non_empty_series(primary_df, split_column)
    sentence_series = _normalized_non_empty_series(primary_df, sentence_column)
    if split_series is None or sentence_series is None:
        return SentenceLeakageResult(
            mode="split_column",
            splits_checked=[],
            overlapping_sentence_count=0,
            sample_leaked_sentences=[],
            affected_clips_by_split={},
            total_affected_clips=0,
        )

    valid_idx = split_series.index.intersection(sentence_series.index)
    if valid_idx.empty:
        return SentenceLeakageResult(
            mode="split_column",
            splits_checked=[],
            overlapping_sentence_count=0,
            sample_leaked_sentences=[],
            affected_clips_by_split={},
            total_affected_clips=0,
        )

    norm_sentences = sentence_series.loc[valid_idx].map(_normalize_sentence_for_leakage)
    non_empty_mask = norm_sentences != ""
    if not non_empty_mask.any():
        return SentenceLeakageResult(
            mode="split_column",
            splits_checked=[],
            overlapping_sentence_count=0,
            sample_leaked_sentences=[],
            affected_clips_by_split={},
            total_affected_clips=0,
        )

    scoped = pd.DataFrame(
        {
            "split": split_series.loc[valid_idx][non_empty_mask],
            "sentence": norm_sentences[non_empty_mask],
        }
    )
    splits = list(dict.fromkeys(scoped["split"].tolist()))
    if len(splits) < 2:
        return SentenceLeakageResult(
            mode="split_column",
            splits_checked=splits,
            overlapping_sentence_count=0,
            sample_leaked_sentences=[],
            affected_clips_by_split={s: 0 for s in splits},
            total_affected_clips=0,
        )

    sentences_by_split: dict[str, pd.Series] = {
        split_name: scoped.loc[scoped["split"] == split_name, "sentence"]
        for split_name in splits
    }

    pair_overlaps = []
    warnings = []
    all_overlapping: set[str] = set()

    for split_a, split_b in combinations(splits, 2):
        series_a = sentences_by_split[split_a]
        series_b = sentences_by_split[split_b]
        overlap = sorted(set(series_a) & set(series_b))
        if not overlap:
            continue
        overlap_set = set(overlap)
        all_overlapping.update(overlap_set)
        count_a = int(series_a.isin(overlap_set).sum())
        count_b = int(series_b.isin(overlap_set).sum())
        pair_total = count_a + count_b
        pair_overlaps.append(
            SentenceLeakagePair(
                split_a=split_a,
                split_b=split_b,
                overlapping_sentence_count=len(overlap),
                sample_leaked_sentences=overlap[:max_samples],
                affected_clips={split_a: count_a, split_b: count_b},
                total_affected_clips=pair_total,
            )
        )
        warnings.append(
            f"Sentence leakage: {len(overlap)} overlapping normalized sentence(s) "
            f"between '{split_a}' and '{split_b}' affecting {pair_total} clip(s) "
            f"({split_a}: {count_a}, {split_b}: {count_b})."
        )

    affected_clips_by_split = {
        split_name: int(series.isin(all_overlapping).sum()) if all_overlapping else 0
        for split_name, series in sentences_by_split.items()
    }
    total_affected = sum(affected_clips_by_split.values())
    sorted_overlapping = sorted(all_overlapping)

    return SentenceLeakageResult(
        mode="split_column",
        splits_checked=splits,
        overlapping_sentence_count=len(sorted_overlapping),
        sample_leaked_sentences=sorted_overlapping[:max_samples],
        affected_clips_by_split=affected_clips_by_split,
        total_affected_clips=total_affected,
        pair_overlaps=pair_overlaps,
        warnings=warnings,
    )


def check_split_demographic_coverage(
    source: pd.DataFrame | str | Path,
    *,
    split_column: str = "split",
    min_clips_per_slice: int = 5,
) -> DemographicCoverageResult:
    """Compare gender, age, and accent coverage across dataset splits."""
    df = _coerce_speaker_table(source)
    split_series = _normalized_non_empty_series(df, split_column)
    if split_series is None or split_series.empty:
        return DemographicCoverageResult(splits_checked=[])

    splits = list(dict.fromkeys(split_series.tolist()))
    if len(splits) < 2:
        return DemographicCoverageResult(splits_checked=splits)

    accent_col = "accents" if "accents" in df.columns else "accent"
    demographic_columns = [
        col for col in ("gender", "age", accent_col) if col in df.columns
    ]
    if not demographic_columns:
        return DemographicCoverageResult(splits_checked=splits)

    missing_by_split: dict[str, dict[str, list[str]]] = {}
    low_count_slices: dict[str, dict[str, dict[str, int]]] = {}
    warnings: list[str] = []

    for col in demographic_columns:
        col_series = _normalized_non_empty_series(df, col)
        if col_series is None or col_series.empty:
            continue

        valid_idx = split_series.index.intersection(col_series.index)
        if valid_idx.empty:
            continue

        scoped = pd.DataFrame(
            {
                "split": split_series.loc[valid_idx],
                "value": col_series.loc[valid_idx],
            }
        )
        scoped = scoped[scoped["value"].str.lower() != "unspecified"]
        if scoped.empty:
            continue

        all_values = set(scoped["value"].tolist())
        for split_name in splits:
            split_values = scoped.loc[scoped["split"] == split_name, "value"]
            counts = {
                str(k): int(v) for k, v in split_values.value_counts().items()
            }
            missing = sorted(all_values - set(counts.keys()))
            if missing:
                missing_by_split.setdefault(split_name, {})[col] = missing
                warnings.append(
                    f"Demographic coverage gap: '{split_name}' split is missing "
                    f"{col} value(s) present in other splits: {', '.join(missing)}."
                )

            low = {
                k: v for k, v in sorted(counts.items()) if v < min_clips_per_slice
            }
            if low:
                low_count_slices.setdefault(split_name, {})[col] = low
                details = ", ".join(f"{k} ({v})" for k, v in low.items())
                warnings.append(
                    f"Low demographic coverage: '{split_name}' split has "
                    f"{len(low)} {col} slice(s) with fewer than "
                    f"{min_clips_per_slice} clip(s): {details}."
                )

    return DemographicCoverageResult(
        splits_checked=splits,
        missing_by_split=missing_by_split,
        low_count_slices=low_count_slices,
        warnings=warnings,
    )


_URL_OR_HTML_RE = re.compile(r"(?:https?://\S+|www\.\S+|<[^>]+>)", re.IGNORECASE)
_DIGIT_RE = re.compile(r"[0-9]")


def analyze_transcript_hygiene(sentences: Sequence[Any]) -> TranscriptHygieneResult:
    """Count empty/whitespace, digit, URL/HTML, and non-printable issues in sentences."""
    empty_or_whitespace = 0
    unexpanded_digits = 0
    urls_or_html = 0
    non_printable_chars = 0

    for value in sentences:
        if pd.isna(value):
            continue
        text = str(value)
        if not text.strip():
            empty_or_whitespace += 1
            continue
        if _DIGIT_RE.search(text):
            unexpanded_digits += 1
        if _URL_OR_HTML_RE.search(text):
            urls_or_html += 1
        if any(
            unicodedata.category(ch).startswith("C") and ch not in ("\t", "\n", "\r")
            for ch in text
        ):
            non_printable_chars += 1

    return TranscriptHygieneResult(
        empty_or_whitespace=empty_or_whitespace,
        unexpanded_digits=unexpanded_digits,
        urls_or_html=urls_or_html,
        non_printable_chars=non_printable_chars,
    )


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

    transcript_hygiene: TranscriptHygieneResult | None = None
    if sentence_series is not None:
        transcript_hygiene = analyze_transcript_hygiene(sentence_series.tolist())
        if transcript_hygiene.empty_or_whitespace:
            warnings.append(
                f"Transcript hygiene: {transcript_hygiene.empty_or_whitespace} "
                "empty or whitespace-only sentence(s) found."
            )
        if transcript_hygiene.unexpanded_digits:
            warnings.append(
                f"Transcript hygiene: {transcript_hygiene.unexpanded_digits} "
                "sentence(s) contain unexpanded digits (0-9)."
            )
        if transcript_hygiene.urls_or_html:
            warnings.append(
                f"Transcript hygiene: {transcript_hygiene.urls_or_html} "
                "sentence(s) contain URLs or HTML tags."
            )
        if transcript_hygiene.non_printable_chars:
            warnings.append(
                f"Transcript hygiene: {transcript_hygiene.non_printable_chars} "
                "sentence(s) contain unusual non-printable characters."
            )

    if sentence_series is not None:
        script_summary = analyze_unicode_scripts(sentence_series.tolist())

        mixed_count = len(script_summary["mixed_script_sentences"])
        if mixed_count:
            warnings.append(
                f"Unicode script consistency: {mixed_count} sentence(s) contain "
                "multiple Unicode scripts."
            )

        outlier_count = len(script_summary["unexpected_script_sentences"])
        dominant_scripts = script_summary["dominant_scripts"]
        if outlier_count and dominant_scripts:
            expected = ", ".join(dominant_scripts)
            warnings.append(
                f"Unicode script consistency: {outlier_count} sentence(s) have "
                f"a dominant script outside the corpus baseline ({expected})."
            )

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

    speaker_leakage: SpeakerLeakageResult | None = None
    if "split" in df.columns and speaker_series is not None:
        speaker_leakage = check_speaker_leakage(df)
        warnings.extend(speaker_leakage.warnings)

    sentence_leakage: SentenceLeakageResult | None = None
    if "split" in df.columns and sentence_series is not None:
        sentence_leakage = check_sentence_leakage(df)
        warnings.extend(sentence_leakage.warnings)

    demographic_coverage: DemographicCoverageResult | None = None
    if "split" in df.columns:
        demographic_coverage = check_split_demographic_coverage(df)
        warnings.extend(demographic_coverage.warnings)

    return MetadataAuditResult(
        total_clips=total_clips,
        unique_speakers=unique_speakers,
        missing_values=missing_values,
        gender_distribution=gender_dist,
        age_distribution=age_dist,
        accent_distribution=accent_dist,
        avg_sentence_words=avg_sentence_words,
        warnings=warnings,
        speaker_leakage=speaker_leakage,
        sentence_leakage=sentence_leakage,
        demographic_coverage=demographic_coverage,
        transcript_hygiene=transcript_hygiene,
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
    edge_silence_threshold_sec: float = 1.5,
    relative_path: str | None = None,
) -> AudioFileMetrics:
    """Compute deterministic audio quality metrics for a single audio file.

    ``edge_silence_threshold_sec`` sets the duration (in seconds) above which
    leading or trailing silence sets ``edge_silence_flag`` via a strict ``>``
    comparison. Entirely silent non-empty clips report their full duration at
    both edges.
    """
    path = Path(file_path)
    data, sample_rate = sf.read(path, always_2d=True)
    audio_info = sf.info(path)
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
    silent_mask = np.abs(mono) < silence_threshold
    silence_ratio = (
        round(float(np.mean(silent_mask)), 3) if len(mono) > 0 else 1.0
    )

    num_frames = len(mono)
    if num_frames == 0 or sample_rate <= 0:
        leading_silence_sec = 0.0
        trailing_silence_sec = 0.0
    elif np.all(silent_mask):
        # Empty arrays are excluded above so np.all never runs on an empty mask.
        full_duration = float(num_frames / sample_rate)
        leading_silence_sec = full_duration
        trailing_silence_sec = full_duration
    else:
        leading_samples = int(np.argmin(silent_mask))
        trailing_samples = int(np.argmin(silent_mask[::-1]))
        leading_silence_sec = float(leading_samples / sample_rate)
        trailing_silence_sec = float(trailing_samples / sample_rate)

    edge_silence_flag = bool(
        leading_silence_sec > edge_silence_threshold_sec
        or trailing_silence_sec > edge_silence_threshold_sec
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
        leading_silence_sec=leading_silence_sec,
        trailing_silence_sec=trailing_silence_sec,
        edge_silence_flag=edge_silence_flag,
        audio_format=audio_info.format,
        audio_subtype=audio_info.subtype,
        relative_path=relative_path or path.name,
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
    # Filtering and its exporters require the original MDC column names.
    working = adapt_metadata(metadata, include_hugging_face=False)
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


_DUPLICATE_PREFIX = "Duplicate audio content (SHA-256): "
_HASH_ERROR_PREFIX = "Unable to hash audio file "


def _sha256_file(path: Path) -> str:
    """Hash the original file bytes without loading the entire recording."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _quote_audio_path(path: str) -> str:
    """Produce a reversible JSON string that survives Markdown whitespace collapsing."""
    quoted = json.dumps(path, ensure_ascii=False)
    # Escape component-edge and repeated spaces, other whitespace, C1 and bidi controls.
    return re.sub(
        r'(?<=[ "/]) | (?=[ "/])|[^\S ]|[\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]',
        lambda match: f"\\u{ord(match[0]):04x}",
        quoted,
    )


def is_audio_path_warning(warning: str) -> bool:
    """Identify audit warnings whose filenames need literal presentation."""
    return warning.startswith((_DUPLICATE_PREFIX, _HASH_ERROR_PREFIX))


def audit_audio_directory(
    audio_dir: str | Path,
    max_files: int = 200,
    silence_warn_ratio: float = 0.50,
    metadata: pd.DataFrame | None = None,
    slow_speaking_rate_wps: float = 1.0,
    fast_speaking_rate_wps: float = 4.0,
    snr_threshold_db: float = 20.0,
    clip_threshold: float = 0.99,
    *,
    edge_silence_threshold_sec: float = 1.5,
) -> AudioAuditResult:
    """Scan audio files in a directory and aggregate quality metrics."""
    directory = Path(audio_dir)
    all_audio_files = sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.rstrip().lower() in SUPPORTED_AUDIO_EXTENSIONS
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

    # Build a normalized index of all audio files.
    audio_paths = {
        file_path.relative_to(directory).as_posix()
        for file_path in all_audio_files
    }

    # Index audio files by filename for safe fallback matching.
    audio_paths_by_name: dict[str, list[str]] = {}

    for relative_path in sorted(audio_paths):
        filename = PurePosixPath(relative_path).name
        audio_paths_by_name.setdefault(filename, []).append(relative_path)

    matched_audio_paths: set[str] = set()
    missing_paths: set[str] = set()
    ambiguous_metadata_paths: set[str] = set()
    ambiguous_audio_paths: set[str] = set()

    if paths is not None:
        # Process metadata rows by position because DataFrame indexes
        # are not necessarily unique.
        for position, raw_path in enumerate(paths):
            if pd.isna(raw_path) or not str(raw_path).strip():
                continue

            # Normalize separators and redundant path components.
            metadata_path = PurePosixPath(
                str(raw_path).replace("\\", "/")
            ).as_posix()

            # Prefer an exact normalized relative-path match.
            if metadata_path in audio_paths:
                matched_path = metadata_path

            else:
                # Fall back to filename only when the match is unique.
                filename = PurePosixPath(metadata_path).name
                candidates = audio_paths_by_name.get(filename, [])

                if len(candidates) == 1:
                    matched_path = candidates[0]

                elif len(candidates) > 1:
                    # We cannot determine which recording was intended.
                    ambiguous_metadata_paths.add(metadata_path)
                    ambiguous_audio_paths.update(candidates)
                    continue

                else:
                    missing_paths.add(metadata_path)
                    continue

            matched_audio_paths.add(matched_path)

            # Associate metadata with the actual matched audio path.
            if sentences is not None:
                raw_sentence = sentences.iloc[position]

                if not pd.isna(raw_sentence):
                    sentence_by_path[matched_path] = str(raw_sentence)

            gender = genders.iloc[position] if genders is not None else None
            accent = accents.iloc[position] if accents is not None else None

            gender = (
                str(gender).strip()
                if gender is not None
                and not pd.isna(gender)
                and str(gender).strip()
                else "unspecified"
            )

            accent = (
                str(accent).strip()
                if accent is not None
                and not pd.isna(accent)
                and str(accent).strip()
                else "unspecified"
            )

            demographics_by_path[matched_path] = (gender, accent)

    # Ambiguous recordings must not be classified as definite orphans.
    orphan_paths = (
        audio_paths - matched_audio_paths - ambiguous_audio_paths
        if paths is not None
        else set()
    )

    missing_on_disk_clips = len(missing_paths)
    orphan_audio_files = len(orphan_paths)

    metrics: list[AudioFileMetrics] = []
    sample_rates: dict[int, int] = {}
    channel_counts: dict[int, int] = {}
    audio_formats: dict[str, int] = {}
    audio_subtypes: dict[str, int] = {}
    warnings: list[str] = []
    unreadable_files: list[str] = []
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
    if ambiguous_metadata_paths:
        warnings.append(
            f"{len(ambiguous_metadata_paths)} metadata path(s) "
            "match multiple audio files. These matches were left unresolved."
        )

    paths_by_digest: dict[str, set[str]] = {}
    for file_path in audio_files:
        relative_path = file_path.relative_to(directory).as_posix()
        # Byte identity and decodability are independent, even for corrupt recordings.
        try:
            digest = _sha256_file(file_path)
        except OSError:
            warnings.append(
                f"{_HASH_ERROR_PREFIX}{_quote_audio_path(relative_path)} for duplicate detection."
            )
        else:
            paths_by_digest.setdefault(digest, set()).add(relative_path)

        try:
            sentence = sentence_by_path.get(relative_path)
            item = audit_audio_file(
                file_path,
                sentence=sentence,
                slow_speaking_rate_wps=slow_speaking_rate_wps,
                fast_speaking_rate_wps=fast_speaking_rate_wps,
                snr_threshold_db=snr_threshold_db,
                clip_threshold=clip_threshold,
                edge_silence_threshold_sec=edge_silence_threshold_sec,
                relative_path=relative_path,
            )
        except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive for corrupt files
            warnings.append(f"Failed to read {relative_path}: {exc}")
            unreadable_files.append(relative_path)
            continue

        metrics.append(item)
        sample_rates[item.sample_rate] = sample_rates.get(item.sample_rate, 0) + 1
        channel_counts[item.channels] = channel_counts.get(item.channels, 0) + 1
        if item.audio_format:
            audio_formats[item.audio_format] = audio_formats.get(item.audio_format, 0) + 1
        if item.audio_subtype:
            audio_subtypes[item.audio_subtype] = audio_subtypes.get(item.audio_subtype, 0) + 1

        demographics = demographics_by_path.get(relative_path)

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
    if len(channel_counts) > 1:
        warnings.append(
            f"Inconsistent channel counts detected: {sorted(channel_counts.keys())}."
        )
    if len(audio_formats) > 1:
        warnings.append(
            f"Inconsistent audio formats detected: {sorted(audio_formats.keys())}."
        )
    if len(audio_subtypes) > 1:
        warnings.append(
            f"Inconsistent audio subtypes detected: {sorted(audio_subtypes.keys())}."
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

    groups = (sorted(paths) for paths in paths_by_digest.values() if len(paths) > 1)
    for group in sorted(groups):
        members = ", ".join(_quote_audio_path(path) for path in group)
        warnings.append(f"{_DUPLICATE_PREFIX}{len(group)} files — {members}.")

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
	unreadable_files=unreadable_files,
        channel_counts=channel_counts,
        audio_formats=audio_formats,
        audio_subtypes=audio_subtypes,
    )


AUDIO_FAILURE_CATEGORIES: tuple[str, ...] = (
    "clipped",
    "high_silence",
    "noisy_snr",
    "high_dc_offset",
    "edge_silence",
)


def filter_audio_metrics_df(
    df: pd.DataFrame,
    *,
    failure_categories: Sequence[str] | None = None,
    filename_query: str = "",
    silence_warn_ratio: float = 0.50,
    snr_threshold_db: float | None = 20.0,
    dc_offset_threshold: float = 0.01,
) -> pd.DataFrame:
    """Filter a per-clip audio metrics DataFrame by failure categories and filename substring."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    categories = [str(cat) for cat in (failure_categories or ())]
    invalid = [cat for cat in categories if cat not in AUDIO_FAILURE_CATEGORIES]
    if invalid:
        raise ValueError(f"Unsupported audio failure category: {', '.join(invalid)}")

    if df.empty:
        return df.copy()

    combined_mask = pd.Series(True, index=df.index)

    if categories:
        failure_mask = pd.Series(False, index=df.index)
        for cat in categories:
            if cat == "clipped" and "is_clipped" in df.columns:
                failure_mask |= df["is_clipped"].fillna(False).astype(bool)
            elif cat == "high_silence" and "silence_ratio" in df.columns:
                ratios = pd.to_numeric(df["silence_ratio"], errors="coerce").fillna(0.0)
                failure_mask |= ratios >= silence_warn_ratio
            elif cat == "noisy_snr":
                flag_noisy = (
                    df["snr_flag"].fillna("").astype(str).eq("noisy")
                    if "snr_flag" in df.columns
                    else pd.Series(False, index=df.index)
                )
                if snr_threshold_db is not None and "snr_db" in df.columns:
                    snr_vals = pd.to_numeric(df["snr_db"], errors="coerce")
                    db_noisy = snr_vals.notna() & (snr_vals < snr_threshold_db)
                    failure_mask |= flag_noisy | db_noisy
                else:
                    failure_mask |= flag_noisy
            elif cat == "high_dc_offset" and "dc_offset" in df.columns:
                offsets = pd.to_numeric(df["dc_offset"], errors="coerce").fillna(0.0)
                failure_mask |= offsets > dc_offset_threshold
            elif cat == "edge_silence" and "edge_silence_flag" in df.columns:
                failure_mask |= df["edge_silence_flag"].fillna(False).astype(bool)
        combined_mask &= failure_mask

    cleaned_query = filename_query.strip()
    if cleaned_query:
        if "filename" in df.columns:
            name_mask = (
                df["filename"]
                .fillna("")
                .astype(str)
                .str.contains(cleaned_query, case=False, na=False, regex=False)
            )
            combined_mask &= name_mask
        else:
            combined_mask &= False

    return df.loc[combined_mask].copy()


def collect_quarantine_clips(
    audio: AudioAuditResult | None,
    *,
    silence_warn_ratio: float = 0.50,
    snr_threshold_db: float | None = 20.0,
) -> list[dict[str, Any]]:
    """Collect flagged audio filenames paired with deterministic failure reasons."""
    if audio is None:
        return []
    if not 0.0 <= silence_warn_ratio <= 1.0:
        raise ValueError("silence_warn_ratio must be between 0 and 1")

    entries_by_path: dict[str, tuple[str, list[str]]] = {}

    def record(rel_path: str, filename: str, reason: str) -> None:
        _, reasons = entries_by_path.setdefault(rel_path, (filename, []))
        if reason not in reasons:
            reasons.append(reason)

    for metric in audio.file_metrics:
        rel_path = metric.relative_path or metric.filename
        if metric.is_clipped:
            record(rel_path, metric.filename, "clipped")
        if metric.silence_ratio >= silence_warn_ratio:
            record(rel_path, metric.filename, "high_silence")
        if (
            snr_threshold_db is not None
            and metric.snr_db is not None
            and metric.snr_db < snr_threshold_db
        ):
            record(rel_path, metric.filename, "low_snr")

    for unreadable in audio.unreadable_files:
        rel_path = unreadable.replace("\\", "/")
        record(rel_path, PurePosixPath(rel_path).name, "unreadable")

    for warning in audio.warnings:
        prefix = "Failed to read "
        if warning.startswith(prefix) and ": " in warning:
            failed_name = warning[len(prefix) :].split(": ", 1)[0].strip()
            if failed_name:
                rel_path = failed_name.replace("\\", "/")
                record(rel_path, PurePosixPath(rel_path).name, "unreadable")

    return [
        {"filename": filename, "path": rel_path, "reasons": reasons}
        for rel_path, (filename, reasons) in entries_by_path.items()
    ]


def generate_quarantine_csv(
    audio: AudioAuditResult | None,
    *,
    silence_warn_ratio: float = 0.50,
    snr_threshold_db: float | None = 20.0,
) -> str:
    """Render flagged audio filenames, failure reasons, and paths as CSV."""
    flagged = collect_quarantine_clips(
        audio,
        silence_warn_ratio=silence_warn_ratio,
        snr_threshold_db=snr_threshold_db,
    )
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(("filename", "reasons", "path"))
    for entry in flagged:
        writer.writerow((entry["filename"], ";".join(entry["reasons"]), entry["path"]))
    return output.getvalue()



@dataclass(frozen=True)
class LicenseInfo:
    """What the auditor knows about a dataset license."""

    license_id: str | None
    status: str  # "recognized", "unverified" or "unrecognized"
    reminders: tuple[str, ...] = ()
    warning: str | None = None


_ATTRIBUTION = (
    "Attribution required: credit the creators, link to the license and state any changes."
)
_SHARE_ALIKE = (
    "Share-alike: distribute adapted material under the same or a compatible license."
)
_NON_COMMERCIAL = "Non-commercial: commercial use is not permitted by this license."
_NO_DERIVATIVES = "No derivatives: do not distribute modified versions of the material."

_LICENSE_REMINDERS: dict[str, tuple[str, ...]] = {
    "CC0-1.0": (
        "No attribution legally required; crediting the source is still good practice.",
    ),
    "CC-BY-4.0": (_ATTRIBUTION,),
    "CC-BY-SA-4.0": (_ATTRIBUTION, _SHARE_ALIKE),
    "CC-BY-NC-4.0": (_ATTRIBUTION, _NON_COMMERCIAL),
    "CC-BY-NC-SA-4.0": (_ATTRIBUTION, _NON_COMMERCIAL, _SHARE_ALIKE),
    "CC-BY-ND-4.0": (_ATTRIBUTION, _NO_DERIVATIVES),
    "CC-BY-NC-ND-4.0": (_ATTRIBUTION, _NON_COMMERCIAL, _NO_DERIVATIVES),
        "NOODL-1.0": (
        (
            "NOODL terms can differ by user: read the full license, including "
            "attribution and benefit-sharing conditions."
        ),
    ),
}
_LICENSE_LOOKUP = {key.casefold(): key for key in _LICENSE_REMINDERS}
_LICENSE_LOOKUP["cc0"] = "CC0-1.0"
_UNVERIFIED_NAMES = {"", "unknown", "unverified", "n/a", "none"}


def get_license_info(license_name: str | None) -> LicenseInfo:
    """Match a license ID exactly (ignoring case and extra spaces), never by guessing."""
    key = " ".join((license_name or "").split()).casefold()
    license_id = _LICENSE_LOOKUP.get(key)
    if license_id:
        return LicenseInfo(license_id, "recognized", _LICENSE_REMINDERS[license_id])
    if key in _UNVERIFIED_NAMES or "unverified" in key or key.startswith("verify "):
        return LicenseInfo(
            None,
            "unverified",
            warning=(
                "License is unknown or unverified: confirm the terms on the dataset's "
                "Mozilla Data Collective page before use or redistribution."
            ),
        )
    return LicenseInfo(
        None,
        "unrecognized",
        warning="License is not recognized (custom or misspelled): review its full terms manually.",
    )


def _card_text(value: str) -> str:
    """Keep user-provided labels on one line and out of Markdown markup."""
    text = html.escape(" ".join(value.split()), quote=False)
    return "".join("\\" + c if c in "\\`*_[]|~" else c for c in text)


def _size_category(count: int) -> str:
    bounds = ("1K", "10K", "100K", "1M", "10M", "100M", "1B", "10B", "100B", "1T")
    lower = ""
    for exponent, upper in enumerate(bounds, start=3):
        if count < 10**exponent:
            return f"{lower}n<{upper}"
        lower = f"{upper}<"
    return "n>1T"


def generate_dataset_card(
    dataset_name: str,
    meta: MetadataAuditResult | None = None,
    audio: AudioAuditResult | None = None,
    license_name: str = "unknown",
    language: str = "",
) -> str:
    """Render a Hugging Face dataset card without inferring rights or language."""
    license_id = license_name.strip().lower()
    if not license_id or "verify" in license_id:
        license_id = "unknown"
    elif not all(c.isascii() and (c.isalnum() or c in ".-") for c in license_id):
        license_id = "other"
    languages = list(dict.fromkeys(code.strip() for code in language.split(",") if code.strip()))
    # Audio scans may be capped, so only metadata establishes dataset size.
    sizes = [_size_category(meta.total_clips)] if meta is not None else []
    # JSON strings and arrays are valid YAML flow values, even for codes like "no".
    lines = [
        "---",
        f"license: {json.dumps(license_id)}",
        f"language: {json.dumps(languages)}",
        f"size_categories: {json.dumps(sizes)}",
        "---",
        "",
        f"# Dataset Card for {_card_text(dataset_name)}",
        "",
        f"**License:** {_card_text(license_name) or 'unknown'}",
        "",
        "## Demographic Balance",
        "",
    ]   
    info = get_license_info(license_name)
    if info.reminders:
        # Insert above the "Demographic Balance" heading (the last 3 lines).
        lines[-3:-3] = [*(f"- {r}" for r in info.reminders), ""]
    if meta is None:
        lines.append("Metadata was not audited.")
    else:
        lines.extend([
            f"- Total clips: {meta.total_clips}",
            f"- Unique speakers: {meta.unique_speakers if meta.unique_speakers is not None else 'N/A'}",
        ])
        for label, counts in (
            ("Gender", meta.gender_distribution),
            ("Age", meta.age_distribution),
            ("Top accents", meta.accent_distribution),
        ):
            lines.extend(["", f"### {label}", ""])
            lines.extend(_format_dict_bullets({_card_text(k): v for k, v in counts.items()}))
    lines.extend(["", "## Audio Health", ""])
    if audio is None:
        lines.append("Audio was not audited.")
    else:
        lines.extend([
            f"- Files scanned: {audio.files_scanned}",
            f"- Total duration: {audio.total_duration_sec} seconds",
            f"- Clipped files: {audio.clipped_files}",
            f"- High-silence files: {audio.high_silence_files}",
            f"- Noisy files: {audio.noisy_files}",
            f"- Unreadable files: {len(audio.unreadable_files)}",
        ])
    warnings = [w for result in (meta, audio) if result for w in result.warnings]
    if info.warning:
        warnings.append(info.warning)
    if warnings:
        lines.extend(["", "## Audit warnings", ""])
        lines.extend(f"- {_card_text(w)}" for w in warnings)
    return "\n".join(lines) + "\n"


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
    info = get_license_info(license_name)
    lines.extend(f"- {reminder}" for reminder in info.reminders)
    if info.reminders:
        lines.append("")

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
        if meta.transcript_hygiene is not None:
            hygiene = meta.transcript_hygiene
            lines.extend(
                [
                    "### Transcript Hygiene",
                    f"- **Empty / Whitespace-Only Sentences:** {hygiene.empty_or_whitespace}",
                    f"- **Unexpanded Digits (0-9):** {hygiene.unexpanded_digits}",
                    f"- **URLs or HTML Tags:** {hygiene.urls_or_html}",
                    f"- **Non-Printable Characters:** {hygiene.non_printable_chars}",
                    "",
                ]
            )
        if meta.demographic_coverage is not None and meta.demographic_coverage.splits_checked:
            cov = meta.demographic_coverage
            missing_count = sum(
                len(vals)
                for cols in cov.missing_by_split.values()
                for vals in cols.values()
            )
            low_count = sum(
                len(slices)
                for cols in cov.low_count_slices.values()
                for slices in cols.values()
            )
            lines.extend(
                [
                    "### Split Demographic Coverage",
                    f"- **Splits Checked:** {', '.join(cov.splits_checked)}",
                    f"- **Missing Demographic Values:** {missing_count}",
                    f"- **Low-Count Slices:** {low_count}",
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
                f"- **Channel Counts:** {audio.channel_counts}",
                f"- **Audio Formats:** {audio.audio_formats}",
                f"- **Audio Subtypes:** {audio.audio_subtypes}",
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

    all_warnings: list[str] = []
    if meta:
        all_warnings.extend(meta.warnings)
    if audio:
        all_warnings.extend(audio.warnings)

    if info.warning:
        all_warnings.append(info.warning)
    lines.append("## 3. Warnings & Action Items")
    if all_warnings:
        for warning in all_warnings:
            if is_audio_path_warning(warning):
                warning = _card_text(warning)
            lines.append(f"- ⚠️ {warning}")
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
    info = get_license_info(license_name)
    if info.warning:
        warnings.append(info.warning)
    return {
        "dataset_name": dataset_name,
        "license": license_name,
        "license_info": {**asdict(info), "reminders": list(info.reminders)},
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
    rows: list[tuple[str, str, str]] = [
        ("dataset", "name", dataset_name),
        ("dataset", "license", license_name),
    ]

    def add_values(section: str, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, ensure_ascii=False)
            else:
                rendered = "" if value is None else str(value)
            rows.append((section, key, rendered))

    add_values("license", report["license_info"])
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
        "</header>",
    ]

    reminders = data["license_info"]["reminders"]
    if reminders:
        items = "".join(f"<li>{_html_escape(r)}</li>" for r in reminders)
        parts.append(f"<ul>{items}</ul>")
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
        if meta.transcript_hygiene is not None:
            hygiene = meta.transcript_hygiene
            parts.append("<h3>Transcript Hygiene</h3>")
            parts.append(
                '<table class="data"><tbody>'
                + _html_metric_rows(
                    [
                        ("Empty / Whitespace-Only Sentences", hygiene.empty_or_whitespace),
                        ("Unexpanded Digits (0-9)", hygiene.unexpanded_digits),
                        ("URLs or HTML Tags", hygiene.urls_or_html),
                        ("Non-Printable Characters", hygiene.non_printable_chars),
                    ]
                )
                + "</tbody></table>"
            )
        if meta.demographic_coverage is not None and meta.demographic_coverage.splits_checked:
            cov = meta.demographic_coverage
            missing_count = sum(
                len(vals)
                for cols in cov.missing_by_split.values()
                for vals in cols.values()
            )
            low_count = sum(
                len(slices)
                for cols in cov.low_count_slices.values()
                for slices in cols.values()
            )
            parts.append("<h3>Split Demographic Coverage</h3>")
            parts.append(
                '<table class="data"><tbody>'
                + _html_metric_rows(
                    [
                        ("Splits Checked", ", ".join(cov.splits_checked)),
                        ("Missing Demographic Values", missing_count),
                        ("Low-Count Slices", low_count),
                    ]
                )
                + "</tbody></table>"
            )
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
                    ("Channel Counts", audio.channel_counts),
                    ("Audio Formats", audio.audio_formats),
                    ("Audio Subtypes", audio.audio_subtypes),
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


# --- Deterministic ASR WER / CER evaluation (Issue #82) ---


@dataclass
class SampleEvalResult:
    """Word and character error metrics for a single ground-truth/prediction pair."""

    path: str
    reference: str
    prediction: str
    word_edits: int
    ref_words: int
    wer: float
    char_edits: int
    ref_chars: int
    cer: float


@dataclass
class AsrEvalResult:
    """Corpus-level WER/CER evaluation summary and worst-error examples."""

    total_ground_truth: int
    total_predictions: int
    matched_clips: int
    missing_predictions: int
    unmatched_predictions: int
    exact_matches: int
    total_word_edits: int
    total_ref_words: int
    wer: float
    total_char_edits: int
    total_ref_chars: int
    cer: float
    worst_examples: list[SampleEvalResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def levenshtein_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Compute exact Levenshtein edit distance in O(min(N, M)) space using pure Python."""
    ref_len = len(reference)
    hyp_len = len(hypothesis)
    if ref_len == 0:
        return hyp_len
    if hyp_len == 0:
        return ref_len
    if ref_len < hyp_len:
        reference, hypothesis = hypothesis, reference
        ref_len, hyp_len = hyp_len, ref_len

    previous = list(range(hyp_len + 1))
    for i, ref_item in enumerate(reference, start=1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, start=1):
            cost = 0 if ref_item == hyp_item else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def normalize_asr_text(text: Any) -> str:
    """Normalize text deterministically for ASR scoring: NFKC, casefold, strip punctuation."""
    raw = unicodedata.normalize("NFKC", _coerce_text(text)).casefold()
    # Replace punctuation with spaces instead of empty strings so hyphenated/comma-joined
    # tokens stay separated while Unicode combining marks in non-Latin scripts remain intact.
    cleaned = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in raw)
    return " ".join(cleaned.split())


def _safe_error_rate(edits: int, reference_length: int) -> float:
    if reference_length > 0:
        return round(edits / reference_length, 4)
    return 0.0 if edits == 0 else 1.0


def compute_wer_cer(
    reference: Any,
    hypothesis: Any,
    *,
    normalize: bool = True,
) -> dict[str, Any]:
    """Compute word and character Levenshtein edit counts and error rates for one pair."""
    if normalize:
        ref_text = normalize_asr_text(reference)
        hyp_text = normalize_asr_text(hypothesis)
    else:
        ref_text = _coerce_text(reference).strip()
        hyp_text = _coerce_text(hypothesis).strip()

    ref_words = ref_text.split()
    hyp_words = hyp_text.split()
    word_edits = levenshtein_distance(ref_words, hyp_words)
    char_edits = levenshtein_distance(ref_text, hyp_text)
    ref_word_count = len(ref_words)
    ref_char_count = len(ref_text)
    return {
        "word_edits": word_edits,
        "ref_words": ref_word_count,
        "hyp_words": len(hyp_words),
        "wer": _safe_error_rate(word_edits, ref_word_count),
        "char_edits": char_edits,
        "ref_chars": ref_char_count,
        "hyp_chars": len(hyp_text),
        "cer": _safe_error_rate(char_edits, ref_char_count),
    }


def _load_delimited_text_table(path: str | Path, *, label: str) -> pd.DataFrame:
    """Load a CSV or TSV file strictly while preserving literal text tokens like 'NA'."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"Expected a local CSV or TSV {label} file: {source}")
    delimiter = {".tsv": "\t", ".csv": ","}.get(source.suffix.lower())
    if delimiter is None:
        raise ValueError(f"Expected CSV or TSV {label} file")
    try:
        with source.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            header = next(reader, [])
            if not header or any(not col.strip() or "\0" in col for col in header):
                raise ValueError(f"Missing or invalid {label} header")
            if len(set(header)) != len(header):
                raise ValueError(f"Duplicate {label} columns")
            rows: list[list[str]] = []
            for row in reader:
                if len(row) != len(header) or any("\0" in field for field in row):
                    raise ValueError(f"Malformed {label} record at line {reader.line_num}")
                rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"Malformed {label} file: {exc}") from exc
    return pd.DataFrame(rows, columns=header, dtype=object)


def load_ground_truth_table(path: str | Path) -> pd.DataFrame:
    """Load ground-truth TSV/CSV/Parquet metadata while preserving literal transcript strings."""
    source = Path(path)
    if source.suffix.lower() in {".tsv", ".csv"}:
        return adapt_metadata(_load_delimited_text_table(source, label="ground truth"))
    return load_metadata_tsv(source)


def load_predictions_table(path: str | Path) -> pd.DataFrame:
    """Load an ASR predictions CSV or TSV file preserving literal text strings."""
    return _load_delimited_text_table(path, label="predictions")


def _adapt_predictions(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Predictions must be a pandas DataFrame")
    adapted = df.copy()
    if "path" not in adapted.columns:
        for alias in ("audio_file", "file_name", "filename", "clip"):
            if alias in adapted.columns:
                adapted["path"] = _column_series(adapted, alias)
                break
    if "prediction" not in adapted.columns:
        for alias in ("hypothesis", "pred", "transcript", "text"):
            if alias in adapted.columns:
                adapted["prediction"] = _column_series(adapted, alias)
                break
    if not {"path", "prediction"}.issubset(adapted.columns):
        raise ValueError("Predictions must contain 'path' and 'prediction' columns.")
    return adapted


def _index_text_column(
    df: pd.DataFrame,
    text_column: str,
    *,
    label: str,
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    paths = _column_series(df, "path")
    texts = _column_series(df, text_column)
    if paths is None or texts is None:
        raise ValueError(f"Missing required columns in {label}.")
    for raw_path, raw_text in zip(paths.tolist(), texts.tolist(), strict=True):
        clip = _coerce_text(raw_path).strip()
        if not clip:
            raise ValueError(f"Empty clip path found in {label}.")
        if clip in mapping:
            raise ValueError(f"Duplicate clip path in {label}: {clip}")
        mapping[clip] = _coerce_text(raw_text)
    return mapping


def evaluate_asr_predictions(
    ground_truth: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    top_k: int = 10,
    normalize: bool = True,
) -> AsrEvalResult:
    """Evaluate ASR predictions deterministically against ground-truth transcripts."""
    if top_k < 0:
        raise ValueError("--top-k must be 0 or greater.")

    gt_adapted = adapt_metadata(ground_truth)
    if not {"path", "sentence"}.issubset(gt_adapted.columns):
        raise ValueError("Ground truth metadata must contain 'path' and 'sentence' columns.")
    pred_adapted = _adapt_predictions(predictions)

    gt_map = _index_text_column(gt_adapted, "sentence", label="ground truth")
    pred_map = _index_text_column(pred_adapted, "prediction", label="predictions")
    if not gt_map:
        raise ValueError("Ground truth contains no evaluation rows.")

    matched_keys = [clip for clip in gt_map if clip in pred_map]
    if not matched_keys:
        raise ValueError("No overlapping clip paths between ground truth and predictions.")

    missing_predictions = len(gt_map) - len(matched_keys)
    unmatched_predictions = len(pred_map) - len(matched_keys)

    total_word_edits = 0
    total_ref_words = 0
    total_char_edits = 0
    total_ref_chars = 0
    exact_matches = 0
    error_samples: list[SampleEvalResult] = []

    for clip in matched_keys:
        reference = gt_map[clip]
        prediction = pred_map[clip]
        scores = compute_wer_cer(reference, prediction, normalize=normalize)
        total_word_edits += scores["word_edits"]
        total_ref_words += scores["ref_words"]
        total_char_edits += scores["char_edits"]
        total_ref_chars += scores["ref_chars"]
        if scores["word_edits"] == 0 and scores["char_edits"] == 0:
            exact_matches += 1
        else:
            error_samples.append(
                SampleEvalResult(
                    path=clip,
                    reference=reference,
                    prediction=prediction,
                    word_edits=scores["word_edits"],
                    ref_words=scores["ref_words"],
                    wer=scores["wer"],
                    char_edits=scores["char_edits"],
                    ref_chars=scores["ref_chars"],
                    cer=scores["cer"],
                )
            )

    error_samples.sort(
        key=lambda item: (
            -item.wer,
            -item.word_edits,
            -item.cer,
            -item.char_edits,
            item.path,
        )
    )
    worst_examples = error_samples[:top_k] if top_k > 0 else []

    warnings: list[str] = []
    if missing_predictions:
        warnings.append(
            f"Missing predictions for {missing_predictions} ground-truth clip(s)."
        )
    if unmatched_predictions:
        warnings.append(
            f"Ignored {unmatched_predictions} prediction(s) not found in ground truth."
        )

    return AsrEvalResult(
        total_ground_truth=len(gt_map),
        total_predictions=len(pred_map),
        matched_clips=len(matched_keys),
        missing_predictions=missing_predictions,
        unmatched_predictions=unmatched_predictions,
        exact_matches=exact_matches,
        total_word_edits=total_word_edits,
        total_ref_words=total_ref_words,
        wer=_safe_error_rate(total_word_edits, total_ref_words),
        total_char_edits=total_char_edits,
        total_ref_chars=total_ref_chars,
        cer=_safe_error_rate(total_char_edits, total_ref_chars),
        worst_examples=worst_examples,
        warnings=warnings,
    )


def _md_cell(text: str) -> str:
    return " ".join(text.replace("|", "\\|").splitlines()).strip()


def generate_eval_markdown_report(result: AsrEvalResult) -> str:
    """Render deterministic ASR evaluation results as Markdown."""
    lines = [
        "# MDC ASR Evaluation Report",
        "",
        "## Summary",
        (
            f"- **Matched Clips:** {result.matched_clips} / {result.total_ground_truth} "
            f"(predictions rows: {result.total_predictions})"
        ),
        f"- **Exact Matches:** {result.exact_matches}",
        (
            f"- **Overall WER:** {result.wer:.2%} "
            f"({result.total_word_edits} word edits / {result.total_ref_words} ref words)"
        ),
        (
            f"- **Overall CER:** {result.cer:.2%} "
            f"({result.total_char_edits} char edits / {result.total_ref_chars} ref chars)"
        ),
        f"- **Missing Predictions:** {result.missing_predictions}",
        f"- **Unmatched Predictions:** {result.unmatched_predictions}",
        "",
        "## Worst-Error Examples",
    ]
    if result.worst_examples:
        lines.extend(
            [
                "| Path | WER | CER | Word Edits | Reference | Prediction |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for sample in result.worst_examples:
            lines.append(
                f"| {_md_cell(sample.path)} | {sample.wer:.2%} | {sample.cer:.2%} | "
                f"{sample.word_edits}/{sample.ref_words} | "
                f"{_md_cell(sample.reference)} | {_md_cell(sample.prediction)} |"
            )
    else:
        lines.append("- None (all evaluated predictions match cleanly).")

    if result.warnings:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {warning}" for warning in result.warnings)
    lines.append("")
    return "\n".join(lines)


def generate_eval_json_report(result: AsrEvalResult) -> str:
    """Render deterministic ASR evaluation results as JSON."""
    return json.dumps(asdict(result), indent=2, ensure_ascii=False)


def generate_eval_csv_report(result: AsrEvalResult) -> str:
    """Render deterministic ASR evaluation worst-error rows as CSV."""
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["section", "metric_or_path", "value", "cer", "word_edits", "ref_words", "reference", "prediction"])
    for key, value in (
        ("matched_clips", result.matched_clips),
        ("total_ground_truth", result.total_ground_truth),
        ("total_predictions", result.total_predictions),
        ("exact_matches", result.exact_matches),
        ("wer", result.wer),
        ("cer", result.cer),
        ("total_word_edits", result.total_word_edits),
        ("total_ref_words", result.total_ref_words),
        ("total_char_edits", result.total_char_edits),
        ("total_ref_chars", result.total_ref_chars),
        ("missing_predictions", result.missing_predictions),
        ("unmatched_predictions", result.unmatched_predictions),
    ):
        writer.writerow(["summary", key, value, "", "", "", "", ""])
    for sample in result.worst_examples:
        writer.writerow([
            "worst_example",
            sample.path,
            sample.wer,
            sample.cer,
            sample.word_edits,
            sample.ref_words,
            sample.reference,
            sample.prediction,
        ])
    return output.getvalue()
