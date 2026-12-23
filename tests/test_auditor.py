"""Unit tests for mdc_audit.auditor and sample dataset generation."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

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


def test_speaker_dominance_warning() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["speaker1"] * 4 + ["speaker2"] * 6,
            "sentence": [f"sentence {i}" for i in range(10)],
        }
    )

    meta = audit_metadata(df)

    assert any("Speaker dominance" in w for w in meta.warnings)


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


def test_duplicate_sentences_warning() -> None:
    df = pd.DataFrame(
        {
            "client_id": ["s1", "s2", "s3"],
            "sentence": [
                "Hello everyone",
                "Good morning",
                "Hello everyone",
            ],
        }
    )

    meta = audit_metadata(df)

    assert any("Duplicate sentences" in w for w in meta.warnings)    