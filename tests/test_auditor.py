"""Unit tests for mdc_audit.auditor and sample dataset generation."""

import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from mdc_audit import auditor
from mdc_audit.auditor import (
    SPONTANEOUS_SPEECH_COLUMNS,
    _license_info,
    adapt_metadata,
    audit_audio_directory,
    audit_audio_file,
    audit_metadata,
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
    report = generate_html_report("Empty Audit")

    assert "No metadata was provided for this audit." in report
    assert "No audio was scanned for this audit." in report
    assert "License Status: unverified" in report
    assert "Unverified dataset license" in report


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

def test_license_info_cc0():
    info = _license_info("CC0-1.0")

    assert info["license_id"] == "CC0-1.0"
    assert info["license_status"] == "recognized"
    assert "No attribution is required" in info["license_notice"]


def test_license_info_cc_by():
    info = _license_info("CC-BY-4.0")

    assert info["license_status"] == "recognized"
    assert "Attribution is required" in info["license_notice"]


def test_license_info_cc_by_sa():
    info = _license_info("CC-BY-SA-4.0")

    assert info["license_status"] == "recognized"
    assert "same or a compatible license" in info["license_notice"]


def test_license_info_unknown():
    info = _license_info("CUSTOM-LICENSE")

    assert info["license_id"] == "CUSTOM-LICENSE"
    assert info["license_status"] == "unverified"
    assert "Check the original" in info["license_notice"]


def test_license_info_with_description():
    info = _license_info("CC-BY-4.0 (verify on MDC)")

    assert info["license_id"] == "CC-BY-4.0"
    assert info["license_status"] == "recognized"


def test_license_guidance_appears_in_all_report_formats() -> None:
    license_name = "CC-BY-SA-4.0"

    markdown = generate_markdown_report(
        "Test Dataset", license_name=license_name
    )
    html_report = generate_html_report(
        "Test Dataset", license_name=license_name
    )
    json_report = json.loads(
        generate_json_report("Test Dataset", license_name=license_name)
    )
    csv_rows = list(
        csv.DictReader(
            generate_csv_report("Test Dataset", license_name=license_name).splitlines()
        )
    )

    assert "License Status:** recognized" in markdown
    assert "same or a compatible license" in markdown
    assert "License Status: recognized" in html_report
    assert "same or a compatible license" in html_report

    assert json_report["license_status"] == "recognized"
    assert "same or a compatible license" in json_report["license_notice"]

    csv_data = {row["metric"]: row["value"] for row in csv_rows}
    assert csv_data["license_status"] == "recognized"
    assert "same or a compatible license" in csv_data["license_notice"]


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

def test_speaker_dominance_boundary_not_flagged() -> None:
    df = pd.DataFrame(
        {
            "client_id": (
                ["speaker1"] * 3
                + ["speaker2"] * 3
                + ["speaker3"] * 2
                + ["speaker4"] * 2
            ),
            "sentence": [f"sentence {i}" for i in range(10)],
        }
    )

    meta = audit_metadata(df)

    assert not any("Speaker dominance" in w for w in meta.warnings)


def test_dc_offset_is_calculated_correctly(tmp_path: Path) -> None:
    waveform = np.full(8000, 0.2, dtype=np.float32)
    path = tmp_path / "offset.wav"
    sf.write(path, waveform, 8000, subtype="FLOAT")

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
        sf.write(tmp_path / "ok.wav ", np.ones(100), 8000)
    df = pd.DataFrame({"path": ["ok.wav ", "ok.wav"]})
    result = auditor.filter_metadata(df, tmp_path, exclude_clipped=True)
    assert result.metadata["path"].tolist() == ["ok.wav"]
    assert result.exclusion_counts == ({"invalid_path": 1} if os.name == "nt" else {"clipped": 1})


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

    assert any("Duplicate sentences" in w for w in meta.warnings)


def test_filter_nonfinite_guard_is_opt_in_for_existing_audits(tmp_path):
    path = tmp_path / "invalid.wav"
    sf.write(path, np.full(800, np.nan), 8000, subtype="FLOAT")

    assert np.isnan(audit_audio_file(path).peak_amplitude)

    with pytest.raises(ValueError, match="Non-finite"):
        audit_audio_file(path, reject_nonfinite=True)