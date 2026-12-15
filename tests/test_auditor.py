"""Unit tests for mdc_audit.auditor and sample dataset generation."""

from pathlib import Path

import pandas as pd

from mdc_audit.auditor import (
    audit_audio_directory,
    audit_metadata,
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

    audio = audit_audio_directory(clips_dir, max_files=20)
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


def test_custom_gender_imbalance_threshold() -> None:
    df = pd.DataFrame(
        {
            "gender": ["male_masculine"] * 6 + ["female_feminine"] * 4,
        }
    )
    default_result = audit_metadata(df)
    custom_result = audit_metadata(df, gender_imbalance_threshold=0.65)

    assert not any("Gender imbalance" in warning for warning in default_result.warnings)
    assert any("Gender imbalance" in warning for warning in custom_result.warnings)


def test_custom_audio_warning_thresholds(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    clips_dir = tmp_path / "clips"
    clips_dir.mkdir()
    samples = np.array([0.0, 0.20, 0.50, 0.80, 0.995, 0.10], dtype=np.float32)
    sf.write(clips_dir / "threshold.wav", samples, 8000)

    result = audit_audio_directory(
        clips_dir,
        clip_threshold=0.90,
        silence_warn_ratio=0.20,
    )

    assert result.clipped_files == 1
    assert result.high_silence_files == 1
    assert any(">= 0.90" in warning for warning in result.warnings)
