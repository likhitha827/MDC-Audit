"""Regression tests for Streamlit flagged-WAV playback selection."""

import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from mdc_audit.audio_preview import list_flagged_wav_clips, read_wav_preview


def _wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00" * 40)
    return path


def _metric(name: str, *, clipped: bool = False, silence: float = 0.0):
    return SimpleNamespace(filename=name, is_clipped=clipped, silence_ratio=silence)


def test_lists_only_flagged_wav_files(tmp_path: Path) -> None:
    _wav(tmp_path / "clipped.wav")
    _wav(tmp_path / "silent.wav")
    _wav(tmp_path / "fine.wav")
    _wav(tmp_path / "both.wav")
    (tmp_path / "other.mp3").write_bytes(b"not a wav")

    metrics = [
        _metric("clipped.wav", clipped=True),
        _metric("silent.wav", silence=0.5),
        _metric("fine.wav", silence=0.49),
        _metric("both.wav", clipped=True, silence=0.9),
        _metric("other.mp3", clipped=True),
    ]
    clips = list_flagged_wav_clips(tmp_path, metrics, silence_threshold=0.5)
    assert [clip.relative_name for clip in clips] == ["clipped.wav", "silent.wav", "both.wav"]
    assert clips[0].reasons == ("Clipping",)
    assert clips[1].reasons == ("High silence",)
    assert clips[2].reasons == ("Clipping", "High silence")


def test_nested_wav_is_selectable_with_relative_name(tmp_path: Path) -> None:
    path = _wav(tmp_path / "nested" / "audio.wav")
    clips = list_flagged_wav_clips(tmp_path, [_metric("audio.wav", clipped=True)], 0.5)
    assert len(clips) == 1
    assert clips[0].path == path
    assert clips[0].relative_name == "nested/audio.wav"
    assert read_wav_preview(clips[0].path).startswith(b"RIFF")


def test_ambiguous_basenames_are_not_misidentified(tmp_path: Path) -> None:
    _wav(tmp_path / "one" / "clip.wav")
    _wav(tmp_path / "two" / "clip.wav")
    assert list_flagged_wav_clips(
        tmp_path, [_metric("clip.wav", clipped=True)], 0.5
    ) == []


def test_duplicate_basenames_match_when_relative_path_is_set(tmp_path: Path) -> None:
    first = _wav(tmp_path / "one" / "clip.wav")
    second = _wav(tmp_path / "two" / "clip.wav")
    metrics = [
        SimpleNamespace(
            filename="clip.wav",
            relative_path="one/clip.wav",
            is_clipped=True,
            silence_ratio=0.0,
        ),
        SimpleNamespace(
            filename="clip.wav",
            relative_path="two/clip.wav",
            is_clipped=False,
            silence_ratio=0.8,
        ),
    ]
    clips = list_flagged_wav_clips(tmp_path, metrics, 0.5)
    assert [(c.path, c.relative_name, c.reasons) for c in clips] == [
        (first, "one/clip.wav", ("Clipping",)),
        (second, "two/clip.wav", ("High silence",)),
    ]


def test_empty_or_missing_directory_has_no_previews(tmp_path: Path) -> None:
    flagged = [_metric("missing.wav", clipped=True)]
    assert list_flagged_wav_clips(tmp_path, flagged, 0.5) == []
    assert list_flagged_wav_clips(tmp_path / "missing", flagged, 0.5) == []
    assert list_flagged_wav_clips(None, flagged, 0.5) == []


def test_preview_rejects_missing_invalid_and_oversized_wav(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_wav_preview(tmp_path / "missing.wav")
    invalid = tmp_path / "invalid.wav"
    invalid.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="not a valid WAV"):
        read_wav_preview(invalid)
    valid = _wav(tmp_path / "valid.wav")
    with pytest.raises(ValueError, match="preview limit"):
        read_wav_preview(valid, max_bytes=16)


def test_symlink_outside_audit_directory_is_excluded(tmp_path: Path) -> None:
    root = tmp_path / "clips"
    root.mkdir()
    external = _wav(tmp_path / "outside.wav")
    try:
        (root / "external.wav").symlink_to(external)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable")
    assert list_flagged_wav_clips(
        root, [_metric("external.wav", clipped=True)], 0.5
    ) == []
