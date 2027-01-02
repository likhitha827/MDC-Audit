"""Unit tests for mdc_audit.auditor and sample dataset generation."""

import csv
import errno
import hashlib
import html
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from mdc_audit import auditor
from mdc_audit.auditor import (
    SPONTANEOUS_SPEECH_COLUMNS,
    adapt_metadata,
    audit_audio_directory,
    audit_audio_file,
    audit_metadata,
    check_sentence_leakage,
    check_speaker_leakage,
    check_split_demographic_coverage,
    detect_metadata_schema,
    generate_csv_report,
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
    load_metadata_tsv,
)
from mdc_audit.sample_data import create_sample_dataset


def test_create_and_audit_sample_dataset(tmp_path: Path) -> None:
    tsv_path, clips_dir = create_sample_dataset(tmp_path, num_clips=12)
    assert tsv_path.is_file()
    assert clips_dir.is_dir()

    df = load_metadata_tsv(tsv_path)
    meta = audit_metadata(df)
    assert meta.total_clips == 12
    assert meta.unique_speakers == 8
    assert meta.avg_sentence_words is not None and meta.avg_sentence_words > 0

    audio = audit_audio_directory(clips_dir, max_files=20, metadata=df)
    assert audio.files_scanned == 12
    assert audio.clipped_files >= 2
    assert audio.high_silence_files >= 1

    report = generate_markdown_report("Test MDC", meta=meta, audio=audio, license_name="CC0-1.0")
    assert "# MDC Dataset Audit Report: Test MDC" in report
    assert "CC0-1.0" in report

def test_gender_imbalance_warning() -> None:
    df = pd.DataFrame(
        {
            "client_id": [f"u{i}" for i in range(10)],
            "sentence": ["hello world"] * 10,
            "gender": ["male_masculine"] * 9 + ["female_feminine"],
            "age": ["twenties"] * 10,
            "accents": ["Indian English"] * 10,
        }
    )
    meta = audit_metadata(df)
    assert any("Gender imbalance" in w for w in meta.warnings)


def test_speaking_rate_is_joined_from_metadata(tmp_path: Path) -> None:
    tsv_path, clips_dir = create_sample_dataset(tmp_path, num_clips=4)
    df = load_metadata_tsv(tsv_path)
    audio = audit_audio_directory(clips_dir, metadata=df)

    assert audio.files_scanned == 4
    assert all(metric.sentence_word_count is not None for metric in audio.file_metrics)
    assert all(metric.speaking_rate_wps is not None for metric in audio.file_metrics)
    assert all(metric.speaking_rate_wps > 0 for metric in audio.file_metrics)


def test_speaking_rate_flags_slow_and_fast_clips(tmp_path: Path) -> None:
    slow_file = tmp_path / "slow.wav"
    fast_file = tmp_path / "fast.wav"
    sample_rate = 1000
    waveform = np.zeros(sample_rate * 2, dtype=np.float32)
    sf.write(slow_file, waveform, sample_rate)
    sf.write(fast_file, waveform, sample_rate)

    slow = audit_audio_file(slow_file, sentence="one", slow_speaking_rate_wps=1.0)
    fast = audit_audio_file(
        fast_file,
        sentence="one two three four five six seven eight nine",
        fast_speaking_rate_wps=4.0,
    )
    assert slow.speaking_rate_wps == 0.5
    assert slow.speaking_rate_flag == "slow"
    assert fast.speaking_rate_flag == "fast"


def test_speaking_rate_is_unavailable_without_matching_sentence(tmp_path: Path) -> None:
    _, clips_dir = create_sample_dataset(tmp_path, num_clips=1)
    audio = audit_audio_directory(clips_dir)
    assert audio.file_metrics[0].speaking_rate_wps is None
    assert audio.file_metrics[0].speaking_rate_flag is None


def test_json_report_contains_metadata_audio_and_warnings(tmp_path: Path) -> None:
    _, clips_dir = create_sample_dataset(tmp_path, num_clips=4)
    meta = audit_metadata(
        pd.DataFrame({"gender": ["male", "female"], "sentence": ["hello", "world"]})
    )
    audio = audit_audio_directory(clips_dir)
    report = json.loads(
        generate_json_report("JSON dataset", meta, audio, "CC0-1.0")
    )

    assert report["dataset_name"] == "JSON dataset"
    assert report["license"] == "CC0-1.0"
    assert report["metadata"]["total_clips"] == 2
    assert report["audio"]["files_scanned"] == 4
    assert isinstance(report["warnings"], list)


def test_csv_report_is_parseable_and_includes_audio_file_metrics(tmp_path: Path) -> None:
    _, clips_dir = create_sample_dataset(tmp_path, num_clips=3)
    audio = audit_audio_directory(clips_dir)
    report = generate_csv_report("CSV dataset", audio=audio, license_name="CC-BY-4.0")
    rows = list(csv.DictReader(report.splitlines()))

    assert rows[0] == {
        "section": "dataset",
        "metric": "name",
        "value": "CSV dataset",
    }
    assert any(row["section"] == "audio" and row["metric"] == "files_scanned" for row in rows)
    assert any(row["section"].startswith("audio_file_") for row in rows)


def test_snr_estimation_distinguishes_clean_and_noisy_audio(tmp_path: Path) -> None:
    sample_rate = 8000
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.01, sample_rate * 2).astype(np.float32)
    clean_signal = np.zeros(sample_rate * 2, dtype=np.float32)
    clean_signal[sample_rate // 2 : sample_rate] = 0.5
    clean_signal[sample_rate + sample_rate // 2 :] = 0.5
    noisy_signal = clean_signal + noise

    clean_path = tmp_path / "clean.wav"
    noisy_path = tmp_path / "noisy.wav"
    sf.write(clean_path, clean_signal + noise * 0.1, sample_rate)
    sf.write(noisy_path, noisy_signal, sample_rate)

    clean = audit_audio_file(clean_path, snr_threshold_db=35.0)
    noisy = audit_audio_file(noisy_path, snr_threshold_db=35.0)

    assert clean.snr_db is not None
    assert noisy.snr_db is not None
    assert clean.snr_db > noisy.snr_db
    assert noisy.snr_flag == "noisy"


def test_snr_threshold_is_configurable_and_boundary_is_not_flagged(tmp_path: Path) -> None:
    sample_rate = 8000
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.02, sample_rate).astype(np.float32)
    signal = np.full(sample_rate, 0.2, dtype=np.float32)
    path = tmp_path / "threshold.wav"
    sf.write(path, signal + noise, sample_rate)

    measured = audit_audio_file(path)
    assert measured.snr_db is not None
    flagged = audit_audio_file(path, snr_threshold_db=measured.snr_db + 0.1)
    accepted = audit_audio_file(path, snr_threshold_db=measured.snr_db)

    assert flagged.snr_flag == "noisy"
    assert accepted.snr_flag is None


def test_silent_audio_has_unavailable_snr(tmp_path: Path) -> None:
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(8000, dtype=np.float32), 8000)

    metrics = audit_audio_file(path)

    assert metrics.snr_db is None
    assert metrics.snr_flag is None


def test_audio_directory_reports_low_snr_clips(tmp_path: Path) -> None:
    sample_rate = 8000
    rng = np.random.default_rng(11)
    waveform = rng.normal(0.0, 0.1, sample_rate).astype(np.float32)
    sf.write(tmp_path / "noisy.wav", waveform, sample_rate)

    result = audit_audio_directory(tmp_path, snr_threshold_db=30.0)

    assert result.noisy_files == 1
    assert any("estimated SNR below 30.0 dB" in warning for warning in result.warnings)

def test_audio_directory_cross_references_metadata_and_files(
    tmp_path: Path,
) -> None:
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()

    sf.write(
        clips_dir / "clip-1.wav",
        np.zeros(8000, dtype=np.float32),
        8000,
    )
    sf.write(
        clips_dir / "orphan.wav",
        np.zeros(8000, dtype=np.float32),
        8000,
    )

    # Metadata references one existing and one missing file.
    metadata = pd.DataFrame(
        {
            "path": ["clip-1.wav", "missing.wav"],
            "sentence": ["Hello world", "Missing audio"],
        }
    )

    result = audit_audio_directory(
        clips_dir,
        metadata=metadata,
        max_files=1,
    )

    assert result.missing_on_disk_clips == 1
    assert result.orphan_audio_files == 1

    assert any(
        "missing on disk" in warning
        for warning in result.warnings
    )
    assert any(
        "not referenced in metadata" in warning
        for warning in result.warnings
    )

    # Quality scanning is limited, but cross-referencing covers all files.
    assert result.files_scanned == 1
    # Verify Markdown report.
    markdown = generate_markdown_report(
        "Cross-reference test",
        audio=result,
    )
    assert "**Missing-on-Disk Clips:** 1" in markdown
    assert "**Orphan Audio Files:** 1" in markdown

    # Verify JSON report.
    json_report = json.loads(
        generate_json_report(
            "Cross-reference test",
            audio=result,
        )
    )
    assert json_report["audio"]["missing_on_disk_clips"] == 1
    assert json_report["audio"]["orphan_audio_files"] == 1

    # Verify HTML report.
    html_report = generate_html_report(
        "Cross-reference test",
        audio=result,
    )
    assert "Missing-on-Disk Clips" in html_report
    assert "Orphan Audio Files" in html_report


def test_audio_directory_matches_equivalent_metadata_paths(
    tmp_path: Path,
) -> None:
    path_cases = [
        ("clips", "a.wav"),       # A: clips directory, filename
        (".", "a.wav"),           # B: dataset root, filename
        ("clips", "clips/a.wav"), # C: clips directory, prefixed path
        ("clips", "./a.wav"),     # D: clips directory, redundant prefix
    ]

    for index, (audio_subdir, metadata_path) in enumerate(path_cases):
        dataset_dir = tmp_path / f"case-{index}"
        clips_dir = dataset_dir / "clips"
        clips_dir.mkdir(parents=True)

        sf.write(
            clips_dir / "a.wav",
            np.zeros(8000, dtype=np.float32),
            8000,
        )

        audio_dir = dataset_dir if audio_subdir == "." else clips_dir
        metadata = pd.DataFrame(
            {
                "path": [metadata_path],
                "sentence": ["Hello world"],
            }
        )

        result = audit_audio_directory(audio_dir, metadata=metadata)

        assert result.missing_on_disk_clips == 0, metadata_path
        assert result.orphan_audio_files == 0, metadata_path


def test_audio_directory_reports_ambiguous_filename_matches(
    tmp_path: Path,
) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()

    for directory in (first_dir, second_dir):
        sf.write(
            directory / "a.wav",
            np.zeros(8000, dtype=np.float32),
            8000,
        )

    metadata = pd.DataFrame(
        {
            "path": ["a.wav"],
            "sentence": ["Hello world"],
        }
    )

    result = audit_audio_directory(tmp_path, metadata=metadata)

    assert result.missing_on_disk_clips == 0
    assert result.orphan_audio_files == 0
    assert any(
        "multiple audio files" in warning
        for warning in result.warnings
    )


def test_html_report_contains_sections_and_metrics(tmp_path: Path) -> None:
    _, clips_dir = create_sample_dataset(tmp_path, num_clips=6)
    meta = audit_metadata(
        pd.DataFrame(
            {
                "client_id": [f"u{i}" for i in range(6)],
                "sentence": ["hello world"] * 6,
                "gender": ["male", "female"] * 3,
                "age": ["twenties"] * 6,
                "accents": ["Indian English"] * 6,
            }
        )
    )
    audio = audit_audio_directory(clips_dir, metadata=None)
    report = generate_html_report(
        "HTML <Dataset>", meta=meta, audio=audio, license_name="CC0-1.0"
    )

    assert report.startswith("<!DOCTYPE html>")
    assert "<style>" in report
    assert "HTML &lt;Dataset&gt;" in report
    assert "CC0-1.0" in report
    assert "Metadata &amp; Demographic Balance" in report
    assert "Audio Health" in report
    assert "Warnings &amp; Action Items" in report
    assert "Gender Distribution" in report
    assert "Per-Clip Audio Metrics" in report
    assert "Total Clips" in report
    assert "Files Scanned" in report
    assert "http://" not in report and "https://" not in report
    assert "<link" not in report and "<script" not in report
def test_html_report_escapes_dataset_values() -> None:
    meta = audit_metadata(
        pd.DataFrame(
            {
                "sentence": ["hello"],
                "gender": ["<script>alert('x')</script>"],
                "age": ['"><img src=x onerror=alert(1)>'],
                "accents": ["O'Brien"],
            }
        )
    )
    report = generate_html_report(
        "<b>Unsafe</b>",
        meta=meta,
        license_name="<i>license</i>",
    )

    assert "<script>alert" not in report
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in report
    assert "<img src=x" not in report
    assert "&lt;b&gt;Unsafe&lt;/b&gt;" in report
    assert "&lt;i&gt;license&lt;/i&gt;" in report
    assert "Gender imbalance" in report or "High missing metadata" in report


def test_html_report_handles_missing_sections() -> None:
    report = generate_html_report("Empty Audit", license_name="CC0-1.0")

    assert "No metadata was provided for this audit." in report
    assert "No audio was scanned for this audit." in report
    assert "No major quality or balance warnings detected." in report


def test_spontaneous_speech_adapter_maps_actual_schema(tmp_path: Path) -> None:
    rows = [
        {
            "client_id": "speaker-a",
            "audio_id": 1,
            "audio_file": "spontaneous-speech-en-1.wav",
            "duration_ms": 1500,
            "prompt_id": 10,
            "prompt": "Tell us about your day.",
            "transcription": "Today was a calm and quiet day.",
            "votes": 2,
            "age": "thirties",
            "gender": "female_feminine",
            "accents": "British English",
            "variant": "en-GB",
            "language": "English",
            "prompt_upvotes": 5,
            "prompt_reports": 0,
            "is_edited": 1,
            "split": "train",
            "char_per_sec": 18.5,
            "quality_tags": "clean|validated",
        },
        {
            "client_id": "speaker-b",
            "audio_id": 2,
            "audio_file": "spontaneous-speech-en-2.wav",
            "duration_ms": 1800,
            "prompt_id": 11,
            "prompt": "Describe your home town.",
            "transcription": "My home town has a river and old bridges.",
            "votes": 1,
            "age": "thirties",
            "gender": "male_masculine",
            "accents": "British English",
            "variant": "en-GB",
            "language": "English",
            "prompt_upvotes": 3,
            "prompt_reports": 0,
            "is_edited": 0,
            "split": "dev",
            "char_per_sec": 20.0,
            "quality_tags": "clean",
        },
    ]
    assert set(SPONTANEOUS_SPEECH_COLUMNS) <= set(rows[0])
    tsv_path = tmp_path / "ss-corpus-en.tsv"
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)

    raw = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    assert detect_metadata_schema(raw) == "spontaneous_speech"
    adapted = adapt_metadata(raw)
    assert list(adapted["path"]) == ["spontaneous-speech-en-1.wav", "spontaneous-speech-en-2.wav"]
    assert list(adapted["sentence"]) == [
        "Today was a calm and quiet day.",
        "My home town has a river and old bridges.",
    ]

    df = load_metadata_tsv(tsv_path)
    meta = audit_metadata(df)
    assert meta.total_clips == 2
    assert meta.unique_speakers == 2
    assert meta.gender_distribution == {"female_feminine": 1, "male_masculine": 1}
    assert meta.age_distribution == {"thirties": 2}
    assert meta.accent_distribution == {"British English": 2}
    assert meta.avg_sentence_words is not None and meta.avg_sentence_words > 0
    assert meta.missing_values["path"] == 0
    assert meta.missing_values["sentence"] == 0

    clips = tmp_path / "clips"
    clips.mkdir()
    for row in rows:
        sf.write(clips / row["audio_file"], np.zeros(8000, dtype=np.float32), 8000)
    audio = audit_audio_directory(clips, metadata=df)
    assert audio.files_scanned == 2
    assert all(metric.sentence_word_count is not None for metric in audio.file_metrics)
    assert all(metric.speaking_rate_wps is not None for metric in audio.file_metrics)


@pytest.mark.parametrize("alias", ["text", "transcription"])
def test_hugging_face_preserves_fields_and_index(alias):
    frame = pd.DataFrame(
        {
            "file_name": [" unit/café.wav ", None, " unit/café.wav "],
            alias: ["NA", pd.NA, "NA"],
            "speaker": ["001", "null", "001"],
            "audio": [{"bytes": b"data"}, None, {"bytes": b"data"}],
        },
        index=[9, 1, 9],
        dtype=object,
    )
    original = frame.copy()
    assert detect_metadata_schema(frame) == "hugging_face"
    result = adapt_metadata(frame)
    expected = original.assign(path=original["file_name"], sentence=original[alias])
    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(adapt_metadata(result), result)
    assert result.columns.is_unique


@pytest.mark.parametrize(
    "extra, schema, path, sentence",
    [
        ({"transcription": "spoken"}, "hugging_face", "hf.wav", "spoken"),
        ({"path": "cv.wav"}, "hugging_face", "cv.wav", "caption"),
        ({"sentence": "legacy"}, "hugging_face", "hf.wav", "legacy"),
        ({"audio_file": "ss.wav"}, "hugging_face", "ss.wav", "caption"),
        ({"audio_file": "ss.wav", "transcription": "spoken"},
         "spontaneous_speech", "ss.wav", "spoken"),
        ({"path": None, "sentence": None, "audio_file": "ss.wav", "transcription": "spoken"},
         "common_voice", None, None),
    ],
)
def test_hugging_face_precedence(extra, schema, path, sentence):
    frame = pd.DataFrame([{"file_name": "hf.wav", "text": "caption", **extra}])
    assert detect_metadata_schema(frame) == schema
    result = adapt_metadata(frame)
    assert result["path"].tolist() == [path]
    assert result["sentence"].tolist() == [sentence]
    assert result.columns.is_unique


@pytest.mark.parametrize(
    "fields",
    [
        {"text": "caption"},
        {"file_name": "clip.wav"},
        {"audio": {"path": "clip.wav", "bytes": b"data"}, "text": "caption"},
        {"file_name": {"path": "clip.wav"}, "text": "caption"},
        {"file_name": b"audio", "text": "caption"},
    ],
)
def test_hugging_face_incomplete_or_unsupported(fields):
    frame = pd.DataFrame([fields])
    assert detect_metadata_schema(frame) == "unknown"
    pd.testing.assert_frame_equal(adapt_metadata(frame), frame)


def test_hugging_face_audit_and_audio_join(tmp_path):
    folder = tmp_path / "unit"
    folder.mkdir()
    sf.write(folder / "café.wav", np.zeros(16000), 8000)
    frame = pd.DataFrame(
        {
            "file_name": ["unit/café.wav", "missing.wav"],
            "text": ["ignored", "ignored"],
            "transcription": ["one two three four", None],
            "client_id": ["001", "002"],
        }
    )
    meta = audit_metadata(frame)
    assert meta.total_clips == meta.unique_speakers == 2
    assert meta.missing_values["sentence"] == 1
    assert meta.avg_sentence_words == 4
    audio = audit_audio_directory(tmp_path, metadata=frame)
    assert audio.missing_on_disk_clips == 1
    assert audio.orphan_audio_files == 0
    assert audio.file_metrics[0].speaking_rate_wps == 2.0


@pytest.mark.parametrize("alias", ["text", "transcription"])
def test_ingestion_csv_literals(tmp_path, alias):
    source = tmp_path / "metadata.csv"
    header = ["file_name", alias, "id", "score", "tag", "note", "other", "blank"]
    row = [" unit/café.wav ", 'first, "two"\nnext', "001", "1.2300", "NA", "NULL", "NaN", ""]
    with source.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows([header, row, row, [""] * len(header)])
    original = source.read_bytes()
    frame = load_metadata_tsv(source)
    assert list(frame) == [*header, "path", "sentence"]
    assert frame.iloc[0, :7].tolist() == row[:7]
    assert frame.iloc[0].equals(frame.iloc[1])
    assert frame.path.iloc[0] == row[0] and frame.sentence.iloc[0] == row[1]
    assert pd.isna(frame.blank.iloc[0]) and frame.iloc[2].isna().all()
    assert source.read_bytes() == original


@pytest.mark.parametrize("contents", [
    "file_name,text,text\na,b,c", "file_name,text,\na,b,c",
    "file_name,text\na", "file_name,text\na,b,c", "file_name,text\na,b\n\n",
    "file_name,text\na,b\x00c", 'file_name,text\na,"unfinished',
])
def test_ingestion_csv_malformed(tmp_path, contents):
    source = tmp_path / "metadata.csv"
    source.write_text(contents, encoding="utf8")
    with pytest.raises(ValueError, match="CSV"):
        load_metadata_tsv(source)


@pytest.mark.parametrize("suffix, columns", [
    ("csv", "id,text"), ("csv", "path,sentence"), ("csv", "audio_file,transcription"),
    ("tsv", "path,sentence"),
])
def test_ingestion_legacy_inference(tmp_path, suffix, columns):
    source = tmp_path / f"legacy.{suffix}"
    sep = "\t" if suffix == "tsv" else ","
    source.write_text((columns + "\n001,NA").replace(",", sep), encoding="utf8")
    expected = adapt_metadata(pd.read_csv(source, sep=sep, low_memory=False))
    pd.testing.assert_frame_equal(load_metadata_tsv(source), expected)


@pytest.mark.parametrize("audio, transcript", [
    ("file_name", "text"), ("file_name", "transcription"), ("path", "sentence"),
])
def test_ingestion_parquet_roundtrip(tmp_path, audio, transcript):
    source = tmp_path / "metadata.parquet"
    data = pd.DataFrame({
        audio: [" unit/café.wav ", None], transcript: ["NA", None],
        "number": pd.array([7, None], dtype="Int64"), "score": [1.25, 0.5],
        "extra": [{"speaker": "001"}, None],
    })
    for frame in (data, data.iloc[:0]):
        frame.to_parquet(source, engine="pyarrow", index=False)
        original = source.read_bytes()
        actual = load_metadata_tsv(source)
        expected = adapt_metadata(frame.reset_index(drop=True))
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False)
        assert pd.api.types.is_integer_dtype(actual.number)
        assert pd.api.types.is_float_dtype(actual.score)
        assert actual.isna().equals(expected.isna())
        assert source.read_bytes() == original


@pytest.mark.parametrize("fields", [
    {"audio": [{"bytes": b"data", "path": "a.wav"}], "text": ["x"]},
    {"file_name": [b"bytes"], "text": ["x"]},
    {"path": [{"path": "a.wav"}], "sentence": ["x"]},
    {"file_name": [None], "text": ["x"], "audio": [b"bytes"]},
    {"file_name": ["a.wav"], "text": [b"audio"]},
    {"unknown": []},
])
def test_ingestion_parquet_unsupported(tmp_path, fields):
    source = tmp_path / "data.parquet"
    pd.DataFrame(fields).to_parquet(source, engine="pyarrow")
    with pytest.raises(ValueError, match="file_name"):
        load_metadata_tsv(source)


def test_ingestion_parquet_nullable_demographics(tmp_path):
    source = tmp_path / "metadata.parquet"
    data = pd.DataFrame({
        "file_name": ["a.wav", "b.wav"], "text": ["hello", None],
        "age": pd.array([22, None], dtype="Int64"),
    })
    data.to_parquet(source, engine="pyarrow", index=False)
    loaded = load_metadata_tsv(source)
    assert audit_metadata(loaded).age_distribution == {"22": 1, "unspecified": 1}
    assert pd.api.types.is_integer_dtype(loaded.age) and pd.isna(loaded.age.iloc[1])


def test_ingestion_csv_zero_rows(tmp_path):
    source = tmp_path / "metadata.csv"
    source.write_text("file_name,text,id\n", encoding="utf8")
    frame = load_metadata_tsv(source)
    assert frame.empty and list(frame) == ["file_name", "text", "id", "path", "sentence"]


def test_ingestion_parquet_native_nullable_id(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = tmp_path / "native.parquet"
    table = pa.table({
        "file_name": ["a.wav", "b.wav"], "text": ["a", None],
        "id": [2**53 + 1, None],
    })
    pq.write_table(table, source)
    frame = load_metadata_tsv(source)
    assert pd.api.types.is_integer_dtype(frame.id)
    assert int(frame.id.iloc[0]) == 2**53 + 1
    assert pd.isna(frame.id.iloc[1])


@pytest.mark.parametrize("parquet", [False, True])
def test_compat_duplicate_index(tmp_path, parquet):
    for name, seconds in [("first.wav", 1), ("second.wav", 2)]:
        sf.write(tmp_path / name, np.zeros(8000 * seconds), 8000)
    frame = pd.DataFrame(
        {
            "file_name": ["first.wav", "second.wav"],
            "text": ["one", "one two three four"],
            "gender": ["female", "male"],
            "accent": [None, "south"],
        },
        index=[5, 5],
    )
    if parquet:
        source = tmp_path / "metadata.parquet"
        frame.to_parquet(source, engine="pyarrow")
        frame = load_metadata_tsv(source)
    assert frame.index.tolist() == [5, 5]
    original = frame.copy()
    result = audit_audio_directory(tmp_path, metadata=frame)
    pd.testing.assert_frame_equal(frame, original)
    assert [m.speaking_rate_wps for m in result.file_metrics] == [1.0, 2.0]
    assert result.gender_duration_hours == {"female": 0.000278, "male": 0.000556}
    assert result.accent_duration_hours == {"unspecified": 0.000278, "south": 0.000556}
    assert result.missing_on_disk_clips == result.orphan_audio_files == 0


def test_compat_nested_whitespace_and_nulls(tmp_path):
    folder = tmp_path / " café"
    folder.mkdir()
    name = "lesson.wav" if os.name == "nt" else "lesson.wav "
    sf.write(folder / name, np.zeros(8000), 8000, format="WAV")
    frame = pd.DataFrame(
        {
            "file_name": [None, "  ", f"{folder.name}\\{name}", "missing.wav", "missing.wav"],
            "text": [None, "ignored", "two words", None, None],
        },
        index=[9, 2, 8, 4, 4],
    )
    original = frame.copy()
    result = audit_audio_directory(tmp_path, metadata=frame)
    pd.testing.assert_frame_equal(frame, original)
    assert result.missing_on_disk_clips == 1
    assert result.orphan_audio_files == 0
    assert result.file_metrics[0].speaking_rate_wps == 2


@pytest.mark.parametrize("prefix", ["\n", "\ufeff\r\n\r\n", " \t\n\n"])
def test_compat_leading_blank_csv(tmp_path, prefix):
    source = tmp_path / "metadata.csv"
    source.write_bytes(
        (prefix + 'file_name,text,id,a,b,c\n ok.wav," first,\nsecond ",001,NA,NULL,NaN\n').encode()
    )
    result = load_metadata_tsv(source)
    assert result.iloc[0].tolist() == [
        " ok.wav", " first,\nsecond ", "001", "NA", "NULL", "NaN", " ok.wav", " first,\nsecond ",
    ]


@pytest.mark.parametrize("body", [
    "file_name,text,text\na,b,c", "file_name,text\na", "file_name,text\n\n",
    'file_name,text\na,"unfinished', "file_name,,text\na,b,c",
])
def test_compat_malformed_after_blanks(tmp_path, body):
    source = tmp_path / "metadata.csv"
    source.write_bytes(("\n\n" + body).encode())
    with pytest.raises(ValueError, match="CSV"):
        load_metadata_tsv(source)


def test_adapter_preserves_existing_schema_and_does_not_mutate_input() -> None:
    legacy = pd.DataFrame(
        {
            "client_id": ["u1"],
            "path": ["clip-one.wav"],
            "sentence": ["Legacy Common Voice sentence."],
            "gender": ["female_feminine"],
            "age": ["twenties"],
            "accents": ["Indian English"],
        }
    )
    original_columns = list(legacy.columns)
    assert detect_metadata_schema(legacy) == "common_voice"
    adapted = adapt_metadata(legacy)
    assert list(legacy.columns) == original_columns
    assert list(adapted.columns) == original_columns
    assert adapted.equals(legacy)

    both = legacy.assign(audio_file="other.wav", transcription="Other transcript")
    result = adapt_metadata(both)
    assert list(result["path"]) == ["clip-one.wav"]
    assert list(result["sentence"]) == ["Legacy Common Voice sentence."]


def test_spontaneous_speech_adapter_tolerates_missing_and_malformed_fields() -> None:
    partial = pd.DataFrame(
        {
            "audio_file": ["clip.wav", None],
                            "transcription": [123, None],
            "quality_tags": [["unexpected"], None],
        }
    )
    assert detect_metadata_schema(partial) == "spontaneous_speech"
    meta = audit_metadata(partial)
    assert meta.total_clips == 2
    assert meta.unique_speakers is None
    assert meta.missing_values["path"] == 1
    assert meta.missing_values["sentence"] == 1
    assert meta.gender_distribution == {}
    assert meta.avg_sentence_words is not None

    minimal = pd.DataFrame({"audio_file": ["only-audio.wav"]})
    assert detect_metadata_schema(minimal) == "spontaneous_speech_partial"
    minimal_meta = audit_metadata(minimal)
    assert minimal_meta.total_clips == 1
    assert minimal_meta.avg_sentence_words is None
    assert minimal_meta.accent_distribution == {}

    no_metadata = pd.DataFrame({"unrelated": ["value"]})
    assert detect_metadata_schema(no_metadata) == "unknown"
    assert audit_metadata(no_metadata).total_clips == 1

    audio = audit_audio_directory(Path("does-not-exist"), metadata=partial)
    assert audio.files_scanned == 0


def test_cli_infers_html_format_from_output_extension(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from mdc_audit.cli import app

    tsv_path, clips_dir = create_sample_dataset(tmp_path / "data", num_clips=3)
    output = tmp_path / "report.html"
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "run",
            "--metadata",
            str(tsv_path),
            "--audio-dir",
            str(clips_dir),
            "--output",
            str(output),
        ],
    )

    assert result.exit_code == 0, result.output
    content = output.read_text(encoding="utf-8")
    assert content.startswith("<!DOCTYPE html>")
    assert "Audio Health" in content


def test_analyze_unicode_scripts_latin_only() -> None:
    result = auditor.analyze_unicode_scripts([
        "Hello world",
        "Good morning!",
    ])

    assert result["dominant_scripts"] == ["LATIN"]
    assert result["script_counts"]["LATIN"] > 0
    assert result["mixed_script_sentences"] == []
    assert result["unexpected_script_sentences"] == []


def test_analyze_unicode_scripts_detects_mixed_scripts() -> None:
    result = auditor.analyze_unicode_scripts([
        "Hello \u0928\u092e\u0938\u094d\u0924\u0947",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
    ])

    assert result["mixed_script_sentences"] == [0]
    assert result["sentences"][0]["script_counts"]["LATIN"] > 0
    assert result["sentences"][0]["script_counts"]["DEVANAGARI"] > 0


def test_analyze_unicode_scripts_detects_unexpected_outlier() -> None:
    result = auditor.analyze_unicode_scripts([
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        "\u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902",
        "Hello world",
    ])

    assert result["dominant_scripts"] == ["DEVANAGARI"]
    assert result["unexpected_script_sentences"] == [2]


def test_analyze_unicode_scripts_ignores_punctuation_digits_and_empty_values() -> None:
    result = auditor.analyze_unicode_scripts([
        "!!! 123 ...",
        None,
        "",
        "\u0928\u092e\u0938\u094d\u0924\u0947 123!",
    ])

    assert result["script_counts"].get("DEVANAGARI", 0) > 0
    assert "LATIN" not in result["script_counts"]
    assert result["mixed_script_sentences"] == []
    assert result["unexpected_script_sentences"] == []


def test_audit_metadata_reports_unicode_script_warnings() -> None:
    df = pd.DataFrame({
        "sentence": [
            "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
            "\u0906\u092a \u0915\u0948\u0938\u0947 \u0939\u0948\u0902",
            "Hello world",
            "\u0928\u092e\u0938\u094d\u0924\u0947 Hello",
        ],
    })

    result = audit_metadata(df)

    assert any(
        "Unicode script consistency" in warning
        and "multiple Unicode scripts" in warning
        for warning in result.warnings
    )
    assert any(
        "Unicode script consistency" in warning
        and "outside the corpus baseline" in warning
        for warning in result.warnings
    )


def test_gender_warning_threshold_is_configurable() -> None:
    df = pd.DataFrame({"gender": ["male_masculine"] * 6 + ["female_feminine"] * 4})
    default = audit_metadata(df)
    sensitive = audit_metadata(df, gender_imbalance_threshold=0.55)
    boundary = audit_metadata(df, gender_imbalance_threshold=0.60)

    assert not any("Gender imbalance" in warning for warning in default.warnings)
    assert any("Gender imbalance" in warning for warning in sensitive.warnings)
    assert not any("Gender imbalance" in warning for warning in boundary.warnings)


def test_audio_warning_thresholds_are_configurable(tmp_path: Path) -> None:
    samples = np.array([0.0, 0.20, 0.50, 0.80, 0.995, 0.10], dtype=np.float32)
    sf.write(tmp_path / "threshold.wav", samples, 8000)

    default = audit_audio_directory(tmp_path)
    custom = audit_audio_directory(tmp_path, clip_threshold=0.90, silence_warn_ratio=0.15)
    strict_clip = audit_audio_directory(tmp_path, clip_threshold=1.00)

    assert default.clipped_files == 1
    assert default.high_silence_files == 0
    assert custom.clipped_files == 1
    assert custom.high_silence_files == 1
    assert strict_clip.clipped_files == 0
    assert any(">= 0.90" in warning for warning in custom.warnings)
    assert any(">= 15% silence" in warning for warning in custom.warnings)

def test_duration_weighted_demographic_balance(tmp_path):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()

    # Create two audio files with different durations.
    sf.write(clips_dir / "male.wav", np.zeros(16000), 8000)
    sf.write(clips_dir / "female.wav", np.zeros(32000), 8000)

    metadata = pd.DataFrame({
        "path": ["male.wav", "female.wav"],
        "sentence": ["Hello there", "Good morning"],
        "gender": ["male", "female"],
        "accents": ["Indian", "British"],
    })

    result = audit_audio_directory(
        clips_dir,
        metadata=metadata,
    )

    # Male: 2 seconds; Female: 4 seconds.
    assert np.isclose(result.gender_duration_hours["male"],
	2 / 3600,
	atol=1e-6,)

    assert np.isclose(
        result.gender_duration_hours["female"],
	4 / 3600,
	atol=1e-6,
    )

    assert np.isclose(
        result.accent_duration_hours["Indian"],
	2 / 3600,
	atol=1e-6,
    )
    assert np.isclose(
        result.accent_duration_hours["British"],
	4 / 3600,
	atol=1e-6,
    )
def test_dc_offset_is_calculated_correctly(tmp_path: Path) -> None:
    sample_rate = 8000
    waveform = np.full(sample_rate, 0.2, dtype=np.float32)
    path = tmp_path / "offset.wav"
    sf.write(path, waveform, sample_rate, subtype="FLOAT")

    metrics = audit_audio_file(path)

    assert metrics.dc_offset == 0.2


def test_zero_crossing_rate_is_calculated_correctly(tmp_path: Path) -> None:
    waveform = np.array(
        [-0.5, -0.5, 0.5, 0.5, -0.5],
        dtype=np.float32,
    )
    path = tmp_path / "zcr.wav"
    sf.write(path, waveform, 8000, subtype="FLOAT")

    metrics = audit_audio_file(path)

    # Two sign changes across four adjacent sample pairs.
    assert metrics.zero_crossing_rate == 0.5


def test_audio_directory_warns_about_high_dc_offset(tmp_path: Path) -> None:
    waveform = np.full(8000, 0.05, dtype=np.float32)
    sf.write(tmp_path / "offset.wav", waveform, 8000, subtype="FLOAT")

    result = audit_audio_directory(tmp_path)

    assert result.file_metrics[0].dc_offset > 0.01
    assert any("DC offset" in warning for warning in result.warnings)


@pytest.fixture
def filter_frame(tmp_path):
    # One second, two words, half silent. The separate steady clip has zero dB SNR.
    sf.write(tmp_path / "half.wav", np.r_[np.zeros(4000), np.ones(4000)], 8000)
    sf.write(tmp_path / "steady.wav", np.full(8000, 0.25), 8000)
    return pd.DataFrame({"path": ["half.wav", "steady.wav"], "sentence": ["two words", "one"]})


@pytest.mark.parametrize(
    ("criteria", "kept", "counts"),
    [
        ({"max_silence": 0.5}, [0, 1], {}),
        ({"max_silence": 0}, [1], {"high_silence": 1}),
        ({"min_snr": 0}, [1], {"snr_unavailable": 1}),
        ({"min_snr": 1}, [], {"snr_unavailable": 1, "low_snr": 1}),
        ({"exclude_clipped": True}, [1], {"clipped": 1}),
        ({"min_wps": 2}, [0], {"slow_speech": 1}),
        ({"max_wps": 1}, [1], {"fast_speech": 1}),
        ({"min_wps": 1, "max_wps": 1}, [1], {"fast_speech": 1}),
        (
            {"exclude_clipped": True, "max_silence": 0.4, "min_snr": 0, "max_wps": 1},
            [1],
            {"clipped": 1, "high_silence": 1, "snr_unavailable": 1, "fast_speech": 1},
        ),
    ],
)
def test_filter_criteria(tmp_path, filter_frame, criteria, kept, counts):
    result = auditor.filter_metadata(filter_frame, tmp_path, **criteria)
    pd.testing.assert_frame_equal(result.metadata, filter_frame.iloc[kept])
    assert (result.total_rows, result.retained_rows, result.excluded_rows) == (
        2,
        len(kept),
        2 - len(kept),
    )
    assert result.exclusion_counts == counts


@pytest.mark.parametrize(
    "criteria",
    [
        {},
        {"exclude_clipped": False},
        {"max_silence": -0.1},
        {"max_silence": 1.01},
        {"min_wps": -1},
        {"max_wps": -1},
        {"min_wps": 3, "max_wps": 2},
        {"min_snr": float("nan")},
        {"max_wps": float("inf")},
        {"min_wps": float("-inf")},
        {"max_silence": float("nan")},
    ],
)
def test_filter_invalid_thresholds(tmp_path, criteria):
    with pytest.raises(ValueError):
        auditor.filter_metadata(pd.DataFrame(columns=["path"]), tmp_path, **criteria)


def test_filter_unavailable_rate(tmp_path, filter_frame):
    sf.write(tmp_path / "empty.wav", np.array([], dtype=float), 8000)
    df = pd.DataFrame({"path": ["steady.wav", "empty.wav"], "sentence": [pd.NA, "hello"]})
    result = auditor.filter_metadata(df, tmp_path, min_wps=0, max_wps=4)
    assert result.exclusion_counts == {"rate_unavailable": 2}
    assert result.metadata.empty
    assert auditor.filter_metadata(df, tmp_path, max_silence=1).retained_rows == 2
    assert auditor.filter_metadata(df[["path"]], tmp_path, max_wps=1).excluded_rows == 2


def test_filter_preserves_original_rows_and_relative_paths(tmp_path):
    for folder, level in [("a", 0.1), ("b", 1.0)]:
        (tmp_path / folder).mkdir()
        sf.write(tmp_path / folder / "same.wav", np.full(8000, level), 8000)
    df = pd.DataFrame(
        {
            "audio_file": [r"a\same.wav", "b/same.wav", "a/same.wav", r"a\same.wav", "a/same.wav"],
            "transcription": ["one", "two", "three", "one", "too many"],
            "code": ["001", "002", "NA", "001", "003"],
        },
        index=[4, 4, 2, 4, 1],
    )
    original = df.copy(deep=True)
    for _ in range(2):
        result = auditor.filter_metadata(df, tmp_path, exclude_clipped=True, max_wps=1)
        pd.testing.assert_frame_equal(result.metadata, original.iloc[[0, 2, 3]])
        assert result.exclusion_counts == {"clipped": 1, "fast_speech": 1}
    pd.testing.assert_frame_equal(df, original)


def test_filter_covers_every_reference(tmp_path, monkeypatch):
    paths = [f"{i}.wav" for i in range(201)]
    for name in paths:
        (tmp_path / name).touch()
    metric = auditor.AudioFileMetrics(
        "sample", 1, 8000, 1, -10, 0.2, False, 0, dc_offset=0.0, zero_crossing_rate=0.0
    )
    measured = []

    def measure(path, sentence, *, reject_nonfinite):
        assert reject_nonfinite
        measured.append(path.name)
        return metric

    monkeypatch.setattr(auditor, "audit_audio_file", measure)
    df = pd.DataFrame({"path": paths})
    result = auditor.filter_metadata(df, tmp_path, exclude_clipped=True)
    pd.testing.assert_frame_equal(result.metadata, df)
    assert measured == paths


def test_filter_invalid_recordings(tmp_path, monkeypatch):
    root = tmp_path / "clips"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    sf.write(outside, np.full(8000, 0.2), 8000)
    (root / "bad.wav").write_bytes(b"corrupt")
    (root / "blocked.wav").touch()
    original = auditor.audit_audio_file

    def read(path, sentence, *, reject_nonfinite):
        assert path.is_relative_to(root.resolve())
        if path.name == "blocked.wav":
            raise PermissionError
        return original(path, sentence=sentence, reject_nonfinite=reject_nonfinite)

    monkeypatch.setattr(auditor, "audit_audio_file", read)
    df = pd.DataFrame(
        {
            "path": [
                None,
                " ",
                "../outside.wav",
                r"..\outside.wav",
                str(outside),
                "missing.wav",
                "bad.wav",
                "blocked.wav",
            ]
        }
    )
    result = auditor.filter_metadata(df, root, exclude_clipped=True)
    assert result.excluded_rows == len(df)
    assert result.exclusion_counts == {
        "invalid_path": 2,
        "unsafe_path": 3,
        "missing_audio": 1,
        "unreadable_audio": 2,
    }


def test_filter_rejects_escaping_symlink(tmp_path):
    root = tmp_path / "clips"
    root.mkdir()
    outside = tmp_path / "outside.wav"
    sf.write(outside, np.full(100, 0.2), 8000)
    try:
        (root / "link.wav").symlink_to(outside)
    except OSError:
        pytest.skip("Symlinks unavailable")
    result = auditor.filter_metadata(pd.DataFrame({"path": ["link.wav"]}), root, max_silence=1)
    assert result.exclusion_counts == {"unsafe_path": 1}


def test_filter_empty_and_invalid_inputs(tmp_path):
    df = pd.DataFrame(columns=["path", "sentence"])
    with pytest.raises(TypeError, match="boolean"):
        auditor.filter_metadata(df, tmp_path, exclude_clipped="false")
    result = auditor.filter_metadata(df, tmp_path, min_snr=-5)
    assert result.total_rows == result.excluded_rows == result.retained_rows == 0
    with pytest.raises(ValueError, match="path"):
        auditor.filter_metadata(df[["sentence"]], tmp_path, max_silence=1)
    with pytest.raises(ValueError, match="directory"):
        auditor.filter_metadata(df, tmp_path / "missing", max_silence=1)


def test_filter_checks_resolved_path_before_reading(tmp_path, monkeypatch):
    root = tmp_path / "clips"
    root.mkdir()
    link = root / "link.wav"
    link.touch()
    outside = tmp_path / "outside.wav"
    outside.touch()
    resolve = Path.resolve

    def redirect(path, *args, **kwargs):
        return outside if path == link else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirect)
    df = pd.DataFrame({"path": ["link.wav"]})
    assert auditor.filter_metadata(df, root, max_silence=1).exclusion_counts == {"unsafe_path": 1}


def test_filter_trailing_space(tmp_path):
    sf.write(tmp_path / "ok.wav", np.full(100, 0.25), 8000)
    if os.name != "nt":
               sf.write(tmp_path / "ok.wav ", np.ones(100), 8000, format="WAV")
    df = pd.DataFrame({"path": ["ok.wav ", "ok.wav"]})
    result = auditor.filter_metadata(df, tmp_path, exclude_clipped=True)
    assert result.metadata["path"].tolist() == ["ok.wav"]
    assert result.exclusion_counts == (
        {"invalid_path": 1} if os.name == "nt" else {"clipped": 1}
    )

@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "criteria",
    [{"exclude_clipped": True}, {"max_silence": 1}, {"exclude_clipped": True, "max_silence": 1}],
)
def test_filter_nonfinite_samples(tmp_path, value, criteria, monkeypatch):
    audio = np.zeros((800, 2))
    audio[1, 1] = value
    sf.write(tmp_path / "bad.wav", audio, 8000, subtype="FLOAT")
    sf.write(tmp_path / "good.wav", np.zeros(800), 8000)
    reads = []
    read = sf.read

    def count_reads(path, **kwargs):
        reads.append(path.name)
        return read(path, **kwargs)

    monkeypatch.setattr(sf, "read", count_reads)
    df = pd.DataFrame({"path": ["bad.wav", "good.wav"]})
    result = auditor.filter_metadata(df, tmp_path, **criteria)
    assert reads == ["bad.wav", "good.wav"]
    assert result.exclusion_counts == {"nonfinite_audio": 1}
    assert (result.total_rows, result.retained_rows, result.excluded_rows) == (2, 1, 1)
    assert result.metadata["path"].tolist() == ["good.wav"]


def test_filter_nonfinite_required_metrics(tmp_path, monkeypatch):
    (tmp_path / "clip.wav").touch()
    metric = auditor.AudioFileMetrics(
        "clip.wav",
        1,
        8000,
        1,
        -10,
        0.2,
        False,
        np.nan,
        0,
        0,
        snr_db=np.inf,
        speaking_rate_wps=-np.inf,
    )
    monkeypatch.setattr(auditor, "audit_audio_file", lambda *args, **kwargs: metric)
    df = pd.DataFrame({"path": ["clip.wav"]})
    result = auditor.filter_metadata(df, tmp_path, min_wps=0, min_snr=0, max_silence=1)
    assert result.exclusion_counts == {
        "silence_unavailable": 1,
        "snr_unavailable": 1,
        "rate_unavailable": 1,
    }
    assert auditor.filter_metadata(df, tmp_path, exclude_clipped=True).retained_rows == 1


def test_filter_nonfinite_guard_is_opt_in_for_existing_audits(tmp_path):
    path = tmp_path / "invalid.wav"
    sf.write(path, np.full(800, np.nan), 8000, subtype="FLOAT")
    assert np.isnan(audit_audio_file(path).peak_amplitude)
    with pytest.raises(ValueError, match="Non-finite"):
        audit_audio_file(path, reject_nonfinite=True)


def _write_float_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate, subtype="FLOAT")
    return path


@pytest.mark.parametrize(
    (
        "segments",
        "expected_leading",
        "expected_trailing",
        "expected_flag",
        "expected_silence_ratio",
    ),
    [
        ([(2.0, 0.0), (0.5, 0.5)], 2.0, 0.0, True, 0.8),
        ([(0.5, 0.5), (2.0, 0.0)], 0.0, 2.0, True, 0.8),
        ([(0.25, 0.0), (0.5, 0.5), (2.0, 0.0)], 0.25, 2.0, True, 0.818),
        ([(1.0, 0.5)], 0.0, 0.0, False, 0.0),
        ([(0.25, 0.5), (2.0, 0.0), (0.25, 0.5)], 0.0, 0.0, False, 0.8),
        ([(1.0, 0.0), (0.5, 0.5), (1.0, 0.0)], 1.0, 1.0, False, 0.8),
        ([(2.0, 0.0), (0.5, 0.5), (1.75, 0.0)], 2.0, 1.75, True, 0.882),
    ],
    ids=[
        "leading_only",
        "trailing_only",
        "asymmetric_both",
        "no_silence",
        "internal_silence_only",
        "combined_over_threshold_individual_under",
        "both_edges_exceed",
    ],
)
def test_edge_silence_core_measurements(
    tmp_path: Path,
    segments: list[tuple[float, float]],
    expected_leading: float,
    expected_trailing: float,
    expected_flag: bool,
    expected_silence_ratio: float,
) -> None:
    sample_rate = 8000
    waveform = np.concatenate(
        [np.full(round(dur * sample_rate), amp, dtype=np.float32) for dur, amp in segments]
    )
    path = _write_float_wav(tmp_path / "clip.wav", waveform, sample_rate)

    metrics = audit_audio_file(path)

    assert metrics.leading_silence_sec == pytest.approx(expected_leading, rel=0, abs=1e-9)
    assert metrics.trailing_silence_sec == pytest.approx(expected_trailing, rel=0, abs=1e-9)
    assert metrics.edge_silence_flag is expected_flag
    assert metrics.silence_ratio == expected_silence_ratio


@pytest.mark.parametrize("edge_position", ["leading", "trailing"])
@pytest.mark.parametrize(
    ("silent_samples", "expected_flag"),
    [
        (23999, False),
        (24000, False),
        (24001, True),
    ],
    ids=["one_sample_below", "exact_threshold", "one_sample_above"],
)
def test_edge_silence_threshold_boundary_precision(
    tmp_path: Path,
    edge_position: str,
    silent_samples: int,
    expected_flag: bool,
) -> None:
    sample_rate = 16000
    silence = np.zeros(silent_samples, dtype=np.float32)
    active = np.full(1600, 0.5, dtype=np.float32)
    waveform = (
        np.concatenate([silence, active])
        if edge_position == "leading"
        else np.concatenate([active, silence])
    )
    path = _write_float_wav(tmp_path / f"{edge_position}_{silent_samples}.wav", waveform, sample_rate)

    metrics = audit_audio_file(path)
    expected_sec = silent_samples / sample_rate

    if edge_position == "leading":
        assert metrics.leading_silence_sec == pytest.approx(expected_sec, rel=0, abs=1e-9)
        assert metrics.trailing_silence_sec == 0.0
    else:
        assert metrics.leading_silence_sec == 0.0
        assert metrics.trailing_silence_sec == pytest.approx(expected_sec, rel=0, abs=1e-9)
    assert metrics.edge_silence_flag is expected_flag


@pytest.mark.parametrize(
    ("sample_count", "amplitude", "expected_leading", "expected_trailing", "expected_flag"),
    [
        (16000, 0.0, 2.0, 2.0, True),
        (8000, 0.0, 1.0, 1.0, False),
        (1, 0.0, 1 / 8000, 1 / 8000, False),
        (1, 0.5, 0.0, 0.0, False),
        (0, 0.0, 0.0, 0.0, False),
    ],
    ids=[
        "fully_silent_2s",
        "fully_silent_1s",
        "single_silent_sample",
        "single_active_sample",
        "empty_recording",
    ],
)
def test_edge_silence_fully_silent_and_short_recordings(
    tmp_path: Path,
    sample_count: int,
    amplitude: float,
    expected_leading: float,
    expected_trailing: float,
    expected_flag: bool,
) -> None:
    sample_rate = 8000
    waveform = np.full(sample_count, amplitude, dtype=np.float32)
    path = _write_float_wav(tmp_path / "short.wav", waveform, sample_rate)

    metrics = audit_audio_file(path)

    assert metrics.leading_silence_sec == pytest.approx(expected_leading, rel=0, abs=1e-9)
    assert metrics.trailing_silence_sec == pytest.approx(expected_trailing, rel=0, abs=1e-9)
    assert metrics.edge_silence_flag is expected_flag


@pytest.mark.parametrize(
    ("edge_position", "silence_sec", "threshold_sec", "expected_flag"),
    [
        ("leading", 0.75, None, False),
        ("leading", 0.75, 0.5, True),
        ("leading", 0.75, 0.75, False),
        ("leading", 0.75, 1.0, False),
        ("leading", 2.0, None, True),
        ("leading", 2.0, 2.5, False),
        ("trailing", 0.75, None, False),
        ("trailing", 0.75, 0.5, True),
    ],
    ids=[
        "leading_0.75s_default",
        "leading_0.75s_thresh_0.5",
        "leading_0.75s_thresh_0.75",
        "leading_0.75s_thresh_1.0",
        "leading_2.0s_default",
        "leading_2.0s_thresh_2.5_suppressed",
        "trailing_0.75s_default",
        "trailing_0.75s_thresh_0.5",
    ],
)
def test_edge_silence_custom_duration_threshold(
    tmp_path: Path,
    edge_position: str,
    silence_sec: float,
    threshold_sec: float | None,
    expected_flag: bool,
) -> None:
    sample_rate = 8000
    silence = np.zeros(round(silence_sec * sample_rate), dtype=np.float32)
    active = np.full(int(0.25 * sample_rate), 0.5, dtype=np.float32)
    waveform = (
        np.concatenate([silence, active])
        if edge_position == "leading"
        else np.concatenate([active, silence])
    )
    path = _write_float_wav(tmp_path / "custom_thresh.wav", waveform, sample_rate)

    metrics = (
        audit_audio_file(path)
        if threshold_sec is None
        else audit_audio_file(path, edge_silence_threshold_sec=threshold_sec)
    )

    if edge_position == "leading":
        assert metrics.leading_silence_sec == pytest.approx(silence_sec, rel=0, abs=1e-9)
        assert metrics.trailing_silence_sec == 0.0
    else:
        assert metrics.leading_silence_sec == 0.0
        assert metrics.trailing_silence_sec == pytest.approx(silence_sec, rel=0, abs=1e-9)
    assert metrics.edge_silence_flag is expected_flag


def test_edge_silence_custom_amplitude_threshold(tmp_path: Path) -> None:
    sample_rate = 8000
    active = np.full(int(0.5 * sample_rate), 0.5, dtype=np.float32)

    low_pad = np.concatenate([np.full(2 * sample_rate, 0.02, dtype=np.float32), active])
    low_pad_path = _write_float_wav(tmp_path / "low_pad.wav", low_pad, sample_rate)

    default_metrics = audit_audio_file(low_pad_path)
    assert default_metrics.leading_silence_sec == 0.0
    assert default_metrics.trailing_silence_sec == 0.0
    assert default_metrics.edge_silence_flag is False
    assert default_metrics.silence_ratio == 0.0

    custom_metrics = audit_audio_file(low_pad_path, silence_threshold=0.05)
    assert custom_metrics.leading_silence_sec == pytest.approx(2.0, rel=0, abs=1e-9)
    assert custom_metrics.trailing_silence_sec == 0.0
    assert custom_metrics.edge_silence_flag is True
    assert custom_metrics.silence_ratio == 0.8

    boundary_pad = np.concatenate([np.full(2 * sample_rate, 0.125, dtype=np.float32), active])
    boundary_path = _write_float_wav(tmp_path / "boundary_amp.wav", boundary_pad, sample_rate)

    boundary_metrics = audit_audio_file(boundary_path, silence_threshold=0.125)
    assert boundary_metrics.leading_silence_sec == 0.0
    assert boundary_metrics.trailing_silence_sec == 0.0
    assert boundary_metrics.edge_silence_flag is False


def test_edge_silence_stereo_downmix_and_sample_rate(tmp_path: Path) -> None:
    sample_rate = 22050
    lead_frames = 2 * sample_rate
    active_frames = sample_rate // 2
    trail_frames = sample_rate // 2

    lead = np.column_stack(
        [np.full(lead_frames, 0.5, dtype=np.float32), np.full(lead_frames, -0.5, dtype=np.float32)]
    )
    active = np.full((active_frames, 2), 0.5, dtype=np.float32)
    trail = np.column_stack(
        [np.full(trail_frames, 0.5, dtype=np.float32), np.full(trail_frames, -0.5, dtype=np.float32)]
    )
    stereo = np.vstack([lead, active, trail])
    path = _write_float_wav(tmp_path / "stereo.wav", stereo, sample_rate)

    metrics = audit_audio_file(path)

    assert metrics.channels == 2
    assert metrics.sample_rate == sample_rate
    assert metrics.leading_silence_sec == pytest.approx(2.0, rel=0, abs=1e-9)
    assert metrics.trailing_silence_sec == pytest.approx(0.5, rel=0, abs=1e-9)
    assert metrics.edge_silence_flag is True


def test_edge_silence_directory_propagation_and_json_serialization(tmp_path: Path) -> None:
    sample_rate = 8000
    padded = np.concatenate(
        [
            np.zeros(int(0.75 * sample_rate), dtype=np.float32),
            np.full(int(0.25 * sample_rate), 0.5, dtype=np.float32),
        ]
    )
    clean = np.full(sample_rate, 0.5, dtype=np.float32)
    _write_float_wav(tmp_path / "padded.wav", padded, sample_rate)
    _write_float_wav(tmp_path / "clean.wav", clean, sample_rate)

    default_result = audit_audio_directory(tmp_path)
    custom_result = audit_audio_directory(tmp_path, edge_silence_threshold_sec=0.5)

    assert default_result.files_scanned == 2
    assert custom_result.files_scanned == 2

    default_by_name = {m.filename: m for m in default_result.file_metrics}
    custom_by_name = {m.filename: m for m in custom_result.file_metrics}

    assert default_by_name["padded.wav"].edge_silence_flag is False
    assert default_by_name["clean.wav"].edge_silence_flag is False
    assert custom_by_name["padded.wav"].edge_silence_flag is True
    assert custom_by_name["clean.wav"].edge_silence_flag is False

    assert default_by_name["padded.wav"].leading_silence_sec == pytest.approx(0.75, rel=0, abs=1e-9)
    assert custom_by_name["padded.wav"].leading_silence_sec == pytest.approx(0.75, rel=0, abs=1e-9)
    assert default_by_name["padded.wav"].trailing_silence_sec == 0.0
    assert custom_by_name["padded.wav"].trailing_silence_sec == 0.0

    report = json.loads(generate_json_report("Edge Silence Audit", audio=custom_result))
    json_by_name = {m["filename"]: m for m in report["audio"]["file_metrics"]}
    assert json_by_name["padded.wav"]["leading_silence_sec"] == pytest.approx(0.75, rel=0, abs=1e-9)
    assert json_by_name["padded.wav"]["trailing_silence_sec"] == 0.0
    assert json_by_name["padded.wav"]["edge_silence_flag"] is True
    assert json_by_name["padded.wav"]["silence_ratio"] == 0.75


def test_edge_silence_audio_file_metrics_constructor_defaults() -> None:
    metrics = auditor.AudioFileMetrics(
        "clip.wav",
        2.0,
        16000,
        1,
        -12.0,
        0.5,
        False,
        0.1,
        0.002,
        0.05,
        25.5,
        "noisy",
        4,
        2.0,
        "slow",
    )

    assert metrics.snr_db == 25.5
    assert metrics.snr_flag == "noisy"
    assert metrics.sentence_word_count == 4
    assert metrics.speaking_rate_wps == 2.0
    assert metrics.speaking_rate_flag == "slow"
    assert metrics.leading_silence_sec == 0.0
    assert metrics.trailing_silence_sec == 0.0
    assert metrics.edge_silence_flag is False

def test_analyze_unicode_scripts_recognizes_cjk_ideographs() -> None:
    result = auditor.analyze_unicode_scripts(["\u4e2d"])

    assert result["script_counts"] == {"CJK": 1}
    assert result["dominant_scripts"] == ["CJK"]
    assert result["mixed_script_sentences"] == []


def test_audio_directory_warns_for_mixed_channel_counts(tmp_path: Path) -> None:
    mono = np.zeros(8000, dtype=np.float32)
    stereo = np.zeros((8000, 2), dtype=np.float32)
    sf.write(tmp_path / "mono.wav", mono, 8000, subtype="PCM_16")
    sf.write(tmp_path / "stereo.wav", stereo, 8000, subtype="PCM_16")

    result = audit_audio_directory(tmp_path)

    assert result.channel_counts == {1: 1, 2: 1}
    assert any("Inconsistent channel counts" in warning for warning in result.warnings)


def test_audio_directory_warns_for_mixed_audio_subtypes(tmp_path: Path) -> None:
    waveform = np.full(8000, 0.25, dtype=np.float32)
    sf.write(tmp_path / "pcm.wav", waveform, 8000, subtype="PCM_16")
    sf.write(tmp_path / "float.wav", waveform, 8000, subtype="FLOAT")

    result = audit_audio_directory(tmp_path)

    assert result.audio_formats == {"WAV": 2}
    assert result.audio_subtypes == {"PCM_16": 1, "FLOAT": 1}
    assert any("Inconsistent audio subtypes" in warning for warning in result.warnings)


def test_audio_directory_does_not_warn_for_consistent_encoding(tmp_path: Path) -> None:
    waveform = np.full(8000, 0.25, dtype=np.float32)
    sf.write(tmp_path / "first.wav", waveform, 8000, subtype="PCM_16")
    sf.write(tmp_path / "second.wav", waveform, 8000, subtype="PCM_16")

    result = audit_audio_directory(tmp_path)

    assert result.channel_counts == {1: 2}
    assert result.audio_formats == {"WAV": 2}
    assert result.audio_subtypes == {"PCM_16": 2}
    assert not any(
        "Inconsistent channel counts" in warning
        or "Inconsistent audio formats" in warning
        or "Inconsistent audio subtypes" in warning
        for warning in result.warnings
    )


_DUPLICATE_PREFIX = "Duplicate audio content (SHA-256): "


def _duplicate_warnings(result):
    return [w for w in result.warnings if w.startswith(_DUPLICATE_PREFIX)]


def _write_copies(root, *names, frequency=440):
    paths = [root / name for name in names]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    # Include a quiet lead-in so the SNR estimator has a noise floor.
    signal = 0.5 * np.sin(2 * np.pi * frequency * np.arange(8000) / 8000)
    signal[:1600] *= 0.01
    sf.write(paths[0], signal, 8000)
    for path in paths[1:]:
        shutil.copyfile(paths[0], path)


def _hash_helper():
    assert hasattr(auditor, "_sha256_file"), "Missing auditor._sha256_file"
    return auditor._sha256_file


@pytest.mark.parametrize("names", [
    ("a.wav", "b.wav"),
    ("a.wav", "nested/b.wav", "other/c.wav"),
    ("test/a.wav", "train/a.wav"),
])
def test_duplicate_audio_group(tmp_path, names):
    _write_copies(tmp_path, *names)
    result = audit_audio_directory(tmp_path)
    members = ", ".join(f'"{name}"' for name in names)
    assert _duplicate_warnings(result) == [f"{_DUPLICATE_PREFIX}{len(names)} files — {members}."]
    assert result.warnings[-1] == _duplicate_warnings(result)[0]


def test_duplicate_audio_groups_are_deterministic(tmp_path):
    _write_copies(tmp_path, "y.wav", "b.wav")
    _write_copies(tmp_path, "z.wav", "a.wav", frequency=220)
    for _ in range(2):
        assert _duplicate_warnings(audit_audio_directory(tmp_path)) == [
            'Duplicate audio content (SHA-256): 2 files — "a.wav", "z.wav".',
            'Duplicate audio content (SHA-256): 2 files — "b.wav", "y.wav".',
        ]


def test_duplicate_audio_includes_orphans(tmp_path):
    _write_copies(tmp_path, "a.wav", "b.wav")
    meta = pd.DataFrame({"path": ["a.wav"], "sentence": ["hello"]})
    result = audit_audio_directory(tmp_path, metadata=meta)
    assert result.orphan_audio_files == 1
    assert "1 audio file(s) are not referenced in metadata." in result.warnings
    assert result.warnings[-1] == _DUPLICATE_PREFIX + '2 files — "a.wav", "b.wav".'


@pytest.mark.parametrize("limit", [1, 2])
def test_duplicate_audio_respects_max_files(tmp_path, limit):
    _write_copies(tmp_path, "c.wav", "a.wav", "b.wav")
    result = audit_audio_directory(tmp_path, max_files=limit)
    assert result.files_scanned == limit
    pair = _DUPLICATE_PREFIX + '2 files — "a.wav", "b.wav".'
    assert _duplicate_warnings(result) == ([] if limit == 1 else [pair])


def test_duplicate_audio_hashes_selected_paths_once(tmp_path, monkeypatch):
    _write_copies(tmp_path, "c.wav", "a.wav", "b.wav")
    original = _hash_helper()
    calls = []

    def record(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(auditor, "_sha256_file", record)
    meta = pd.DataFrame({"path": ["a.wav"] * 2, "sentence": ["one", "two"]})
    audit_audio_directory(tmp_path, max_files=2, metadata=meta)
    assert sorted(calls) == [tmp_path / "a.wav", tmp_path / "b.wav"]


@pytest.mark.parametrize("kind", ["markdown", "html", "json", "csv", "card"])
def test_duplicate_audio_reports(tmp_path, kind):
    _write_copies(tmp_path, "a.wav", "b.wav")
    result = audit_audio_directory(tmp_path)
    expected = _DUPLICATE_PREFIX + '2 files — "a.wav", "b.wav".'
    if kind == "json":
        data = json.loads(generate_json_report("demo", audio=result))
        assert expected in data["warnings"]
        assert expected in data["audio"]["warnings"]
    elif kind == "csv":
        rows = csv.DictReader(io.StringIO(generate_csv_report("demo", audio=result)))
        assert expected in [r["value"] for r in rows if r["section"] == "warning"]
    elif kind == "html":
        assert html.escape(expected) in generate_html_report("demo", audio=result)
    elif kind == "card":
        assert expected in auditor.generate_dataset_card("demo", audio=result)
    else:
        assert expected in generate_markdown_report("demo", audio=result)


def test_duplicate_audio_hash_failure(tmp_path, monkeypatch):
    _write_copies(tmp_path, "a.wav", "nested/b.wav", "z.wav")
    original = _hash_helper()

    def fail_one(path):
        if path == tmp_path / "nested/b.wav":
            raise OSError(f"private detail: {path}")
        return original(path)

    monkeypatch.setattr(auditor, "_sha256_file", fail_one)
    result = audit_audio_directory(tmp_path)
    assert result.files_scanned == 3
    assert result.total_duration_sec == 3
    assert result.unreadable_files == []
    assert 'Unable to hash audio file "nested/b.wav" for duplicate detection.' in result.warnings
    assert all("private detail" not in w and str(tmp_path) not in w for w in result.warnings)
    assert _duplicate_warnings(result) == [_DUPLICATE_PREFIX + '2 files — "a.wav", "z.wav".']
    assert auditor.collect_quarantine_clips(result) == []


def test_duplicate_audio_corrupt_copies(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"invalid audio")
    shutil.copyfile(tmp_path / "a.wav", tmp_path / "b.wav")
    result = audit_audio_directory(tmp_path)
    assert result.files_scanned == 0
    assert result.unreadable_files == ["a.wav", "b.wav"]
    for name in result.unreadable_files:
        assert any(w.startswith(f"Failed to read {name}:") for w in result.warnings)
    assert _duplicate_warnings(result) == [_DUPLICATE_PREFIX + '2 files — "a.wav", "b.wav".']


def test_sha256_file_reads_bounded_chunks(tmp_path, monkeypatch):
    digest = _hash_helper()
    chunk = 1024 * 1024
    payload = bytes(range(256)) * 8192 + b"tail"
    path = tmp_path / "large.wav"
    path.write_bytes(payload)
    reads = []

    class RecordingStream(io.BytesIO):
        def read(self, size=-1):
            assert 0 < size <= chunk
            reads.append(size)
            return super().read(size)

    def open_stream(self, mode="r"):
        assert self == path and mode == "rb"
        return RecordingStream(payload)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_stream)
        actual = digest(path)
    assert actual == hashlib.sha256(payload).hexdigest()
    assert len(reads) >= 3 and max(reads) == chunk


def test_duplicate_audio_does_not_quarantine(tmp_path):
    _write_copies(tmp_path, "a.wav", "b.wav")
    result = audit_audio_directory(tmp_path)
    assert auditor.collect_quarantine_clips(result) == []
    assert _duplicate_warnings(result)


def test_duplicate_audio_unusual_paths(tmp_path):
    name = "café & [mix].wav"
    if os.name != "nt":
        name = 'café & [mix] <tag> "take"\n2.wav'
    _write_copies(tmp_path, "a.wav", name)
    result = audit_audio_directory(tmp_path)
    expected = _DUPLICATE_PREFIX + f'2 files — "a.wav", {json.dumps(name, ensure_ascii=False)}.'
    assert _duplicate_warnings(result) == [expected]
    assert html.escape(expected) in generate_html_report("demo", audio=result)
    assert expected in json.loads(generate_json_report("demo", audio=result))["warnings"]
    assert r"café &amp; \[mix\]" in auditor.generate_dataset_card("demo", audio=result)


def test_duplicate_audio_symlink_alias(tmp_path):
    _write_copies(tmp_path, "a.wav")
    try:
        (tmp_path / "alias.wav").symlink_to(tmp_path / "a.wav")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or exc.errno in (errno.EPERM, errno.ENOTSUP):
            pytest.skip("File symlinks unavailable on this system")
        raise
    result = audit_audio_directory(tmp_path)
    assert result.files_scanned == 2
    assert _duplicate_warnings(result) == [_DUPLICATE_PREFIX + '2 files — "a.wav", "alias.wav".']


@pytest.mark.parametrize("count", [0, 1, 2])
def test_duplicate_audio_unique_files(tmp_path, count):
    for i in range(count):
        _write_copies(tmp_path, f"{i}.wav", frequency=220 * (i + 1))
    result = audit_audio_directory(tmp_path)
    assert result.files_scanned == count
    assert result.total_duration_sec == count
    assert not _duplicate_warnings(result)


def test_duplicate_audio_metadata_references(tmp_path):
    _write_copies(tmp_path, "a.wav")
    meta = pd.DataFrame({"path": ["a.wav", "a.wav", "missing.wav"], "sentence": ["hi"] * 3})
    result = audit_audio_directory(tmp_path, metadata=meta)
    assert result.files_scanned == 1
    assert result.missing_on_disk_clips == 1
    assert "1 metadata-referenced clip(s) are missing on disk." in result.warnings
    assert not _duplicate_warnings(result)


def test_duplicate_audio_preserves_metrics(tmp_path):
    signal = np.zeros(8000)
    signal[:1600] = 1
    sf.write(tmp_path / "a.wav", signal, 8000)
    shutil.copyfile(tmp_path / "a.wav", tmp_path / "b.wav")
    result = audit_audio_directory(tmp_path)
    assert result.file_metrics == [audit_audio_file(tmp_path / n) for n in ("a.wav", "b.wav")]
    assert result.total_duration_sec == 2
    assert result.avg_duration_sec == 1
    assert result.sample_rates == {8000: 2}
    assert result.clipped_files == result.high_silence_files == 2
    assert any("2 clip(s) show amplitude clipping" in w for w in result.warnings)
    assert any("2 clip(s) contain >= 50% silence" in w for w in result.warnings)


def test_duplicate_audio_report_schemas(tmp_path):
    _write_copies(tmp_path, "a.wav", "b.wav")
    result = audit_audio_directory(tmp_path)
    data = json.loads(generate_json_report("demo", audio=result, license_name="CC0-1.0"))
    assert set(data) == {"dataset_name", "license", "license_info", "metadata", "audio", "warnings"}
    assert data["warnings"] == data["audio"]["warnings"] == result.warnings
    assert len(data["audio"]["file_metrics"]) == 2
    report = generate_csv_report("demo", audio=result, license_name="CC0-1.0")
    rows = csv.DictReader(io.StringIO(report))
    assert rows.fieldnames == ["section", "metric", "value"]
    assert [r["value"] for r in rows if r["section"] == "warning"] == result.warnings


@pytest.mark.parametrize("render", [generate_markdown_report, auditor.generate_dataset_card])
def test_duplicate_audio_reports_preserve_path_whitespace(tmp_path, render):
    _write_copies(tmp_path, "a b.wav", "a  b.wav", " lead.wav")
    result = audit_audio_directory(tmp_path)
    result.warnings.append("Unrelated warning.")
    report = render("demo", audio=result)
    assert "Unrelated warning." in report
    assert '"a b.wav"' in report
    # Markdown escapes each literal backslash once before rendering.
    assert r'"a\\u0020\\u0020b.wav"' in report
    assert r'"\\u0020lead.wav"' in report


@pytest.mark.parametrize("path", [
    "a\u009b\u202e.wav",
    "b\u0080\u009f\u061c\u200e\u200f\u202a\u202c\u2066\u2069.wav",
    " dir/ clip.wav ",
    'café हिन्दी "mix"\n\r\u2028\u2029.wav',
    r"literal\u202e\u0020.wav",
])
def test_duplicate_audio_quotes_display_controls(path):
    quoted = auditor._quote_audio_path(path)
    assert json.loads(quoted) == path
    assert len(quoted.splitlines()) == 1
    if path.startswith("café"):
        assert "café हिन्दी" in quoted
    assert not any(c in quoted for c in "\u009b\u202e\u0080\u009f\u061c\u200e\u200f\u202a\u202c\u2066\u2069")
    if path.startswith(" "):
        assert " " not in quoted


def test_duplicate_audio_control_filenames(tmp_path, monkeypatch):
    _write_copies(tmp_path, "a.wav", "b\u009b.wav", "c\u202e.wav")
    original = _hash_helper()

    def fail_one(path):
        if path.name.startswith("b"):
            raise PermissionError
        return original(path)

    monkeypatch.setattr(auditor, "_sha256_file", fail_one)
    result = audit_audio_directory(tmp_path)
    assert r'Unable to hash audio file "b\u009b.wav" for duplicate detection.' in result.warnings
    assert _duplicate_warnings(result) == [
        _DUPLICATE_PREFIX + r'2 files — "a.wav", "c\u202e.wav".'
    ]


def test_check_speaker_leakage_split_column_detects_overlap() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["spk1", "spk1", "spk2", "spk1", "spk3", "spk2", "spk4"],
            "split": ["train", "train", "train", "dev", "dev", "test", "test"],
            "sentence": ["a", "b", "c", "d", "e", "f", "g"],
        }
    )
    result = check_speaker_leakage(df)
    assert result.mode == "split_column"
    assert result.splits_checked == ["train", "dev", "test"]
    assert result.overlapping_speakers == ["spk1", "spk2"]
    assert result.affected_clips_by_split == {"train": 3, "dev": 1, "test": 1}
    assert result.total_affected_clips == 5
    assert len(result.pair_overlaps) == 2
    assert any("Speaker leakage:" in w and "train" in w and "dev" in w for w in result.warnings)
    assert any("Speaker leakage:" in w and "train" in w and "test" in w for w in result.warnings)


def test_check_speaker_leakage_split_column_no_overlap() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["spk1", "spk2", "spk3", "spk4"],
            "split": ["train", "train", "dev", "test"],
            "sentence": ["a", "b", "c", "d"],
        }
    )
    result = check_speaker_leakage(df)
    assert result.overlapping_speakers == []
    assert result.total_affected_clips == 0
    assert result.pair_overlaps == []
    assert result.warnings == []


def test_check_speaker_leakage_two_tsvs(tmp_path: Path) -> None:
    train_tsv = tmp_path / "train.tsv"
    test_tsv = tmp_path / "test.tsv"
    pd.DataFrame(
        {"client_id": ["s1", "s1", "s2"], "sentence": ["a", "b", "c"]}
    ).to_csv(train_tsv, sep="\t", index=False)
    pd.DataFrame(
        {"client_id": ["s1", "s3"], "sentence": ["d", "e"]}
    ).to_csv(test_tsv, sep="\t", index=False)

    result = check_speaker_leakage(
        train_tsv, test_tsv, primary_name="train", secondary_name="test"
    )
    assert result.mode == "two_tables"
    assert result.overlapping_speakers == ["s1"]
    assert result.affected_clips_by_split == {"train": 2, "test": 1}
    assert result.total_affected_clips == 3
    assert len(result.warnings) == 1
    assert "affecting 3 clip(s)" in result.warnings[0]


def test_audit_metadata_and_reports_flag_speaker_leakage() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["spk_leak", "spk_only_train", "spk_leak"],
            "split": ["train", "train", "test"],
            "sentence": ["hello", "world", "test"],
        }
    )
    meta = audit_metadata(df)
    assert meta.speaker_leakage is not None
    assert meta.speaker_leakage.overlapping_speakers == ["spk_leak"]
    assert any("Speaker leakage:" in w for w in meta.warnings)

    md_report = generate_markdown_report("Leak Test", meta=meta)
    assert "Speaker leakage:" in md_report

    json_report = json.loads(generate_json_report("Leak Test", meta=meta))
    assert any("Speaker leakage:" in w for w in json_report["metadata"]["warnings"])


def test_audit_metadata_transcript_hygiene_flags_and_reports() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "sentence": [
                "   ",
                "I have 42 apples",
                "Visit https://example.com today",
                "Hello <b>world</b>",
                "Bad\x00char here",
                "Clean sentence here",
            ],
        }
    )
    meta = audit_metadata(df)
    assert meta.transcript_hygiene is not None
    assert meta.transcript_hygiene.empty_or_whitespace == 1
    assert meta.transcript_hygiene.unexpanded_digits == 1
    assert meta.transcript_hygiene.urls_or_html == 2
    assert meta.transcript_hygiene.non_printable_chars == 1

    assert any("empty or whitespace-only" in w for w in meta.warnings)
    assert any("unexpanded digits (0-9)" in w for w in meta.warnings)
    assert any("URLs or HTML tags" in w for w in meta.warnings)
    assert any("unusual non-printable characters" in w for w in meta.warnings)

    md_report = generate_markdown_report("Hygiene Test", meta=meta)
    assert "### Transcript Hygiene" in md_report
    assert "**Empty / Whitespace-Only Sentences:** 1" in md_report
    assert "**Unexpanded Digits (0-9):** 1" in md_report
    assert "**URLs or HTML Tags:** 2" in md_report
    assert "**Non-Printable Characters:** 1" in md_report

    json_report = json.loads(generate_json_report("Hygiene Test", meta=meta))
    assert json_report["metadata"]["transcript_hygiene"] == {
        "empty_or_whitespace": 1,
        "unexpanded_digits": 1,
        "urls_or_html": 2,
        "non_printable_chars": 1,
    }
    assert any("Transcript hygiene:" in w for w in json_report["warnings"])

    html_report = generate_html_report("Hygiene Test", meta=meta)
    assert "<h3>Transcript Hygiene</h3>" in html_report
    assert "Unexpanded Digits (0-9)" in html_report
    assert "URLs or HTML Tags" in html_report


def test_audit_metadata_transcript_hygiene_clean() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["s1", "s2"],
            "sentence": ["Hello world", "Good morning"],
        }
    )
    meta = audit_metadata(df)
    assert meta.transcript_hygiene is not None
    assert meta.transcript_hygiene.empty_or_whitespace == 0
    assert meta.transcript_hygiene.unexpanded_digits == 0
    assert meta.transcript_hygiene.urls_or_html == 0
    assert meta.transcript_hygiene.non_printable_chars == 0
    assert not any("Transcript hygiene:" in w for w in meta.warnings)


def test_check_sentence_leakage_split_column_normalizes_and_detects() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["s1", "s2", "s3", "s4", "s5"],
            "split": ["train", "train", "dev", "test", "test"],
            "sentence": [
                "Hello,   world!",
                "Unique train sentence",
                "  hello world? ",
                "HELLO WORLD.",
                "Unique test sentence",
            ],
        }
    )
    result = check_sentence_leakage(df)
    assert result.mode == "split_column"
    assert result.splits_checked == ["train", "dev", "test"]
    assert result.overlapping_sentence_count == 1
    assert result.sample_leaked_sentences == ["hello world"]
    assert result.affected_clips_by_split == {"train": 1, "dev": 1, "test": 1}
    assert result.total_affected_clips == 3
    assert len(result.pair_overlaps) == 3
    assert any("Sentence leakage:" in w for w in result.warnings)


def test_check_sentence_leakage_two_tsvs(tmp_path: Path) -> None:
    train_tsv = tmp_path / "train.tsv"
    test_tsv = tmp_path / "test.tsv"
    pd.DataFrame(
        {"client_id": ["s1", "s2"], "sentence": ["Good morning!", "Only train"]}
    ).to_csv(train_tsv, sep="\t", index=False)
    pd.DataFrame(
        {"client_id": ["s3", "s4"], "sentence": ["  good   morning ", "Only test"]}
    ).to_csv(test_tsv, sep="\t", index=False)

    result = check_sentence_leakage(
        train_tsv, test_tsv, primary_name="train", secondary_name="test"
    )
    assert result.mode == "two_tables"
    assert result.overlapping_sentence_count == 1
    assert result.sample_leaked_sentences == ["good morning"]
    assert result.affected_clips_by_split == {"train": 1, "test": 1}
    assert result.total_affected_clips == 2
    assert len(result.warnings) == 1
    assert "affecting 2 clip(s)" in result.warnings[0]


def test_audit_metadata_and_reports_flag_sentence_leakage() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["s1", "s2"],
            "split": ["train", "test"],
            "sentence": ["Shared sentence!", "shared sentence"],
        }
    )
    meta = audit_metadata(df)
    assert meta.sentence_leakage is not None
    assert meta.sentence_leakage.overlapping_sentence_count == 1
    assert any("Sentence leakage:" in w for w in meta.warnings)

    md_report = generate_markdown_report("Sentence Leak Test", meta=meta)
    assert "Sentence leakage:" in md_report

    json_report = json.loads(generate_json_report("Sentence Leak Test", meta=meta))
    assert any("Sentence leakage:" in w for w in json_report["metadata"]["warnings"])
    assert json_report["metadata"]["sentence_leakage"]["overlapping_sentence_count"] == 1

    html_report = generate_html_report("Sentence Leak Test", meta=meta)
    assert "Sentence leakage:" in html_report


def test_check_split_demographic_coverage_balanced() -> None:
    df = pd.DataFrame(
        {
            "split": ["train"] * 10 + ["test"] * 10,
            "gender": ["female_feminine"] * 5 + ["male_masculine"] * 5 + ["female_feminine"] * 5 + ["male_masculine"] * 5,
            "accent": ["us"] * 5 + ["uk"] * 5 + ["us"] * 5 + ["uk"] * 5,
        }
    )
    result = check_split_demographic_coverage(df, min_clips_per_slice=5)
    assert result.splits_checked == ["train", "test"]
    assert result.missing_by_split == {}
    assert result.low_count_slices == {}
    assert result.warnings == []


def test_check_split_demographic_coverage_gaps_and_reports() -> None:
    df = pd.DataFrame(
        {
            "client_id": [f"s{i}" for i in range(12)],
            "split": ["train"] * 8 + ["test"] * 4,
            "sentence": [f"sentence {i}" for i in range(12)],
            "gender": ["female_feminine"] * 4 + ["male_masculine"] * 4 + ["male_masculine"] * 4,
            "accent": ["us"] * 5 + ["indian"] * 3 + ["us"] * 4,
        }
    )
    meta = audit_metadata(df)
    assert meta.demographic_coverage is not None
    cov = meta.demographic_coverage
    assert cov.missing_by_split == {"test": {"gender": ["female_feminine"], "accent": ["indian"]}}
    assert "indian" in cov.low_count_slices["train"]["accent"]
    assert any("Demographic coverage gap: 'test' split is missing gender" in w for w in meta.warnings)
    assert any("Demographic coverage gap: 'test' split is missing accent" in w for w in meta.warnings)

    md_report = generate_markdown_report("Coverage Test", meta=meta)
    assert "### Split Demographic Coverage" in md_report
    assert "**Missing Demographic Values:** 2" in md_report

    json_report = json.loads(generate_json_report("Coverage Test", meta=meta))
    assert json_report["metadata"]["demographic_coverage"]["missing_by_split"] == {
        "test": {"gender": ["female_feminine"], "accent": ["indian"]}
    }

    html_report = generate_html_report("Coverage Test", meta=meta)
    assert "<h3>Split Demographic Coverage</h3>" in html_report
    assert "Missing Demographic Values" in html_report


def test_split_checks_handle_duplicate_index_with_missing_values() -> None:
    train_df = pd.DataFrame(
        {
            "split": ["train", "train", "train"],
            "client_id": ["s1", None, "s2"],
            "sentence": ["hello world", "only train", None],
            "gender": ["female_feminine", "male_masculine", None],
            "accent": ["us", "indian", "us"],
        }
    )
    test_df = pd.DataFrame(
        {
            "split": ["test", "test", "test"],
            "client_id": [None, "s1", "s3"],
            "sentence": [None, "Hello, world!", "only test"],
            "gender": [None, "male_masculine", "male_masculine"],
            "accent": ["us", None, "us"],
        }
    )
    # pd.concat defaults to ignore_index=False, leaving duplicate index labels [0, 1, 2, 0, 1, 2].
    combined = pd.concat([train_df, test_df])

    cov = check_split_demographic_coverage(combined, min_clips_per_slice=2)
    assert cov.splits_checked == ["train", "test"]
    assert cov.missing_by_split == {"test": {"gender": ["female_feminine"], "accent": ["indian"]}}

    spk = check_speaker_leakage(combined)
    assert spk.overlapping_speakers == ["s1"]
    assert spk.total_affected_clips == 2

    sent = check_sentence_leakage(combined)
    assert sent.overlapping_sentence_count == 1
    assert sent.sample_leaked_sentences == ["hello world"]

    meta = audit_metadata(combined)
    assert meta.demographic_coverage is not None
    assert meta.demographic_coverage.missing_by_split == cov.missing_by_split
    assert meta.speaker_leakage is not None
    assert meta.speaker_leakage.overlapping_speakers == ["s1"]
    assert meta.sentence_leakage is not None
    assert meta.sentence_leakage.overlapping_sentence_count == 1
