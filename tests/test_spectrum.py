"""Tests for the spectrogram and frequency-cutoff inspector (issue #50)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mdc_audit import auditor
from mdc_audit.spectrum import (
    build_spectrogram_figure,
    compute_log_spectrogram,
    describe_cutoff,
    estimate_frequency_cutoff,
    inspect_audio_clip,
    list_audio_clips,
)

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def speech_like(
    sample_rate: int,
    duration: float = 3.0,
    noise_db: float = -50.0,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic broadband 'speech': harmonics plus fricative-like noise bursts."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sample_rate * duration)) / sample_rate
    signal = np.zeros_like(t)
    for k in range(1, int((sample_rate / 2) // 120) + 1):
        freq = 120.0 * k
        amp = (freq / 500.0) ** -1.0 if freq > 500.0 else 1.0
        signal += amp * np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
    signal += 0.5 * rng.standard_normal(len(t)) * (np.sin(2 * np.pi * 3 * t) > 0.8)
    signal /= np.max(np.abs(signal))
    signal += 10 ** (noise_db / 20) * rng.standard_normal(len(t))
    envelope = 0.3 + 0.7 * (np.sin(2 * np.pi * 1.5 * t) > -0.3)
    return (0.5 * signal * envelope).astype(np.float32)


def upsample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    import librosa

    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def write(path: Path, audio: np.ndarray, sample_rate: int) -> Path:
    sf.write(path, audio, sample_rate)
    return path


# --- compute_log_spectrogram -------------------------------------------------


def test_spectrogram_shapes_and_axes():
    sr = 16000
    spec = compute_log_spectrogram(speech_like(sr, 2.0), sr)
    assert spec.n_fft == 2048
    assert spec.hop_length == 512
    assert spec.db.shape[0] == 2048 // 2 + 1
    assert spec.db.shape == (len(spec.frequencies_hz), len(spec.times_sec))
    assert spec.frequencies_hz[0] == 0.0
    assert spec.frequencies_hz[-1] == pytest.approx(sr / 2)
    assert np.all(np.diff(spec.times_sec) > 0)
    assert spec.times_sec[-1] == pytest.approx(2.0, abs=0.1)


def test_spectrogram_is_db_relative_to_peak_and_clipped():
    sr = 8000
    spec = compute_log_spectrogram(speech_like(sr), sr, top_db=80.0)
    assert float(spec.db.max()) == pytest.approx(0.0, abs=1e-4)
    assert float(spec.db.min()) >= -80.0


def test_spectrogram_custom_hop_length():
    sr = 16000
    spec = compute_log_spectrogram(speech_like(sr, 1.0), sr, n_fft=1024, hop_length=256)
    assert spec.n_fft == 1024
    assert spec.hop_length == 256
    assert spec.db.shape[0] == 513


def test_stereo_and_multichannel_match_mono_downmix():
    sr = 16000
    mono = speech_like(sr, 1.5)
    stereo = np.stack([mono, 0.5 * mono], axis=1)
    flipped = stereo.T  # (channels, frames) layout
    a = compute_log_spectrogram(mono, sr)
    b = compute_log_spectrogram(stereo, sr)
    c = compute_log_spectrogram(flipped, sr)
    assert b.db.shape == a.db.shape
    np.testing.assert_allclose(b.db, a.db, atol=1e-3)
    np.testing.assert_allclose(c.db, a.db, atol=1e-3)


def test_short_clip_reduces_fft_size():
    sr = 16000
    short = speech_like(sr, 1.0)[:300]
    spec = compute_log_spectrogram(short, sr)
    assert spec.n_fft == 256
    assert spec.db.shape[0] == 129
    assert np.isfinite(spec.db).all()


def test_very_short_clip_still_computes():
    spec = compute_log_spectrogram(np.array([0.1, -0.2, 0.3], dtype=np.float32), 16000)
    assert spec.n_fft == 16
    assert np.isfinite(spec.db).all()


def test_nan_and_inf_samples_are_sanitized():
    sr = 16000
    audio = speech_like(sr, 1.0)
    audio[10] = np.nan
    audio[20] = np.inf
    spec = compute_log_spectrogram(audio, sr)
    assert np.isfinite(spec.db).all()


def test_empty_audio_and_invalid_rates_raise():
    with pytest.raises(ValueError):
        compute_log_spectrogram(np.zeros(0, dtype=np.float32), 16000)
    with pytest.raises(ValueError):
        compute_log_spectrogram(np.zeros(100, dtype=np.float32), 0)
    with pytest.raises(ValueError):
        compute_log_spectrogram(np.zeros(100, dtype=np.float32), 16000, n_fft=8)
    with pytest.raises(ValueError):
        compute_log_spectrogram(np.zeros((2, 2, 2), dtype=np.float32), 16000)


def test_tone_energy_is_located_at_tone_frequency():
    sr = 16000
    t = np.arange(sr) / sr
    tone = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    spec = compute_log_spectrogram(tone, sr)
    mean_db = spec.db.mean(axis=1)
    assert spec.frequencies_hz[int(np.argmax(mean_db))] == pytest.approx(1000, abs=10)


# --- estimate_frequency_cutoff -----------------------------------------------


@pytest.mark.parametrize("sample_rate", [8000, 16000, 44100, 48000])
def test_native_full_band_audio_is_not_flagged(sample_rate):
    cutoff = estimate_frequency_cutoff(
        compute_log_spectrogram(speech_like(sample_rate), sample_rate)
    )
    assert cutoff.cutoff_hz is None
    assert cutoff.is_low_bandwidth is False
    assert cutoff.nyquist_hz == sample_rate / 2


@pytest.mark.parametrize(
    ("orig_sr", "target_sr", "expected_cutoff"),
    [
        (8000, 16000, 4000),
        (8000, 44100, 4000),
        (8000, 48000, 4000),
        (16000, 44100, 8000),
        (16000, 48000, 8000),
        (22050, 48000, 11025),
        (32000, 48000, 16000),
    ],
)
def test_upsampled_audio_is_flagged_with_source_rate(orig_sr, target_sr, expected_cutoff):
    audio = upsample(speech_like(orig_sr), orig_sr, target_sr)
    cutoff = estimate_frequency_cutoff(compute_log_spectrogram(audio, target_sr))
    assert cutoff.is_low_bandwidth is True
    assert cutoff.cutoff_hz == pytest.approx(expected_cutoff, rel=0.06)
    assert cutoff.cutoff_ratio < 0.9
    assert cutoff.drop_db >= 15.0
    assert cutoff.likely_source_sample_rate == orig_sr


def test_upsampled_audio_with_added_noise_is_still_flagged():
    rng = np.random.default_rng(3)
    audio = upsample(speech_like(8000), 8000, 48000)
    audio = audio + 0.001 * rng.standard_normal(len(audio)).astype(np.float32)
    cutoff = estimate_frequency_cutoff(compute_log_spectrogram(audio, 48000))
    assert cutoff.is_low_bandwidth is True
    assert cutoff.likely_source_sample_rate == 8000


def test_isolated_tone_is_not_reported_as_upsampled():
    sr = 48000
    t = np.arange(sr * 2) / sr
    tone = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    cutoff = estimate_frequency_cutoff(compute_log_spectrogram(tone, sr))
    assert cutoff.is_low_bandwidth is False
    assert cutoff.likely_source_sample_rate is None


def test_silent_spectrogram_has_no_cutoff():
    sr = 16000
    spec = compute_log_spectrogram(np.zeros(sr, dtype=np.float32), sr)
    cutoff = estimate_frequency_cutoff(spec)
    assert cutoff.cutoff_hz is None
    assert cutoff.is_low_bandwidth is False


def test_cutoff_is_deterministic():
    audio = upsample(speech_like(8000), 8000, 48000)
    first = estimate_frequency_cutoff(compute_log_spectrogram(audio, 48000))
    second = estimate_frequency_cutoff(compute_log_spectrogram(audio, 48000))
    assert first.cutoff_hz == second.cutoff_hz
    assert first.drop_db == second.drop_db


def test_helpers_are_reexported_from_auditor():
    audio = upsample(speech_like(8000), 8000, 48000)
    via_auditor = auditor.estimate_frequency_cutoff(auditor.compute_log_spectrogram(audio, 48000))
    direct = estimate_frequency_cutoff(compute_log_spectrogram(audio, 48000))
    assert via_auditor.cutoff_hz == direct.cutoff_hz
    assert via_auditor.is_low_bandwidth is True


# --- inspect_audio_clip ------------------------------------------------------


def test_inspect_mono_upsampled_file(tmp_path):
    path = write(tmp_path / "up.wav", upsample(speech_like(8000), 8000, 48000), 48000)
    result = inspect_audio_clip(path)
    assert result.status == "ok"
    assert result.sample_rate == 48000
    assert result.channels == 1
    assert result.cutoff.is_low_bandwidth is True
    assert "upsampled to 48000 Hz" in describe_cutoff(result)


def test_inspect_stereo_flac_file(tmp_path):
    mono = speech_like(44100)
    path = write(tmp_path / "stereo.flac", np.stack([mono, mono * 0.3], axis=1), 44100)
    result = inspect_audio_clip(path)
    assert result.status == "ok"
    assert result.channels == 2
    assert result.cutoff.is_low_bandwidth is False
    assert "No sharp high-frequency rolloff" in describe_cutoff(result)


def test_inspect_ogg_file(tmp_path):
    path = write(tmp_path / "clip.ogg", upsample(speech_like(8000), 8000, 48000), 48000)
    result = inspect_audio_clip(path)
    assert result.status == "ok"
    assert result.cutoff.is_low_bandwidth is True


def test_inspect_silent_file(tmp_path):
    path = write(tmp_path / "silent.wav", np.zeros(16000, dtype=np.float32), 16000)
    result = inspect_audio_clip(path)
    assert result.status == "silent"
    assert result.spectrogram is None
    assert "silent" in describe_cutoff(result)


def test_inspect_empty_file(tmp_path):
    path = write(tmp_path / "empty.wav", np.zeros(0, dtype=np.float32), 16000)
    result = inspect_audio_clip(path)
    assert result.status == "empty"
    assert result.spectrogram is None


def test_inspect_short_file(tmp_path):
    path = write(tmp_path / "short.wav", speech_like(16000)[:200], 16000)
    result = inspect_audio_clip(path)
    assert result.status == "ok"
    assert result.spectrogram.n_fft < 2048


def test_inspect_missing_file(tmp_path):
    result = inspect_audio_clip(tmp_path / "missing.wav")
    assert result.status == "error"
    assert "not found" in result.message


def test_inspect_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.wav"
    path.write_bytes(b"this is not audio")
    result = inspect_audio_clip(path)
    assert result.status == "error"
    assert "Could not read" in result.message


def test_inspect_directory_path_is_error(tmp_path):
    result = inspect_audio_clip(tmp_path)
    assert result.status == "error"


def test_long_file_is_truncated_to_max_seconds(tmp_path):
    sr = 16000
    path = write(tmp_path / "long.wav", speech_like(sr, 12.0), sr)
    result = inspect_audio_clip(path, max_seconds=5)
    assert result.status == "ok"
    assert result.duration_sec == pytest.approx(12.0)
    assert result.analyzed_sec == pytest.approx(5.0)
    assert "first 5.0 s" in result.message
    full = inspect_audio_clip(path, max_seconds=0)
    assert full.analyzed_sec == pytest.approx(12.0)
    assert full.message is None


def test_list_audio_clips_filters_sorts_and_limits(tmp_path):
    (tmp_path / "nested").mkdir()
    for name in ["b.wav", "a.flac", "nested/c.ogg", "notes.txt", "d.mp3"]:
        (tmp_path / name).write_bytes(b"")
    names = [p.relative_to(tmp_path).as_posix() for p in list_audio_clips(tmp_path)]
    assert names == ["a.flac", "b.wav", "d.mp3", "nested/c.ogg"]
    assert len(list_audio_clips(tmp_path, limit=2)) == 2
    assert list_audio_clips(tmp_path / "missing") == []


# --- Plotly figure -----------------------------------------------------------


def test_figure_contains_heatmap_and_cutoff_line(tmp_path):
    path = write(tmp_path / "up.wav", upsample(speech_like(8000), 8000, 48000), 48000)
    figure = build_spectrogram_figure(inspect_audio_clip(path))
    assert figure.data[0].type == "heatmap"
    assert len(figure.layout.shapes) == 1
    assert figure.layout.shapes[0].y0 == pytest.approx(4000, rel=0.06)
    assert figure.layout.yaxis.title.text == "Frequency (Hz)"


def test_figure_without_cutoff_has_no_line(tmp_path):
    path = write(tmp_path / "native.wav", speech_like(16000), 16000)
    figure = build_spectrogram_figure(inspect_audio_clip(path))
    assert figure.data[0].type == "heatmap"
    assert not figure.layout.shapes


def test_figure_is_downsampled_for_long_clips(tmp_path):
    sr = 48000
    path = write(tmp_path / "long.wav", speech_like(sr, 30.0), sr)
    figure = build_spectrogram_figure(
        inspect_audio_clip(path), max_time_bins=300, max_freq_bins=256
    )
    z = np.asarray(figure.data[0].z)
    assert z.shape[1] <= 300
    assert z.shape[0] <= 256
    assert len(figure.data[0].x) == z.shape[1]
    assert len(figure.data[0].y) == z.shape[0]


def test_figure_requires_spectrogram(tmp_path):
    with pytest.raises(ValueError):
        build_spectrogram_figure(inspect_audio_clip(tmp_path / "missing.wav"))


# --- Streamlit integration ---------------------------------------------------


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP_PATH), default_timeout=120)


def _all_text(at) -> str:
    parts = []
    for collection in (at.success, at.warning, at.info, at.caption):
        parts.extend(str(item.value) for item in collection)
    parts.extend(str(item.value) for item in at.subheader)
    return "\n".join(parts)


def test_streamlit_sample_dataset_shows_inspector():
    at = _app().run()
    assert not at.exception
    assert "Spectrogram & Frequency-Cutoff Inspector" in _all_text(at)
    clip_select = [s for s in at.selectbox if s.label == "Clip to inspect"]
    assert len(clip_select) == 1
    assert len(clip_select[0].options) == 24


def test_streamlit_flags_upsampled_clip_and_scans_folder(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    write(clips / "a_native.wav", speech_like(48000), 48000)
    write(clips / "b_upsampled.wav", upsample(speech_like(8000), 8000, 48000), 48000)
    stereo = upsample(speech_like(16000), 16000, 48000)
    write(clips / "c_stereo.wav", np.stack([stereo, stereo], axis=1), 48000)
    write(clips / "d_silent.wav", np.zeros(48000, dtype=np.float32), 48000)
    (clips / "e_corrupt.wav").write_bytes(b"nope")

    at = _app().run()
    at.sidebar.radio[0].set_value("Local Folder Path").run()
    folder_input = next(t for t in at.sidebar.text_input if t.label == "Path to audio clips folder")
    folder_input.set_value(str(clips)).run()
    assert not at.exception

    select = next(s for s in at.selectbox if s.label == "Clip to inspect")
    select.set_value("b_upsampled.wav").run()
    assert not at.exception
    assert any("Low-bandwidth rolloff detected" in w.value for w in at.warning)

    select = next(s for s in at.selectbox if s.label == "Clip to inspect")
    select.set_value("d_silent.wav").run()
    assert not at.exception
    assert any("silent" in w.value for w in at.warning)

    select = next(s for s in at.selectbox if s.label == "Clip to inspect")
    select.set_value("e_corrupt.wav").run()
    assert not at.exception
    assert any("Could not read" in w.value for w in at.warning)

    scan = next(c for c in at.checkbox if "Scan all" in c.label)
    scan.check().run()
    assert not at.exception
    metric = next(m for m in at.metric if m.label == "Low-Bandwidth Clips")
    assert metric.value == "2 / 5"
