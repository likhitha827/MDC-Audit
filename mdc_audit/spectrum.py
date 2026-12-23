"""Spectrogram and frequency-cutoff inspection helpers for the Streamlit dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

# Detection defaults. A resampling "brick wall" shows up as a sharp drop in the
# average spectrum; the thresholds below were tuned on synthetic speech that was
# band-limited and then upsampled (for example 8 kHz -> 48 kHz).
DEFAULT_N_FFT = 2048
DEFAULT_MIN_DROP_DB = 15.0
DEFAULT_EDGE_WINDOW_HZ = 400.0
DEFAULT_ABOVE_EDGE_DB = -50.0
DEFAULT_BELOW_EDGE_DB = -60.0
DEFAULT_LOW_BANDWIDTH_RATIO = 0.90
DEFAULT_MIN_OCCUPANCY = 0.60
DEFAULT_OCCUPANCY_DB = -40.0
DEFAULT_MAX_SECONDS = 30.0
SILENCE_PEAK = 1e-6

SUPPORTED_INSPECTION_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}

# Common capture sample rates, used to guess the original rate of an upsampled clip.
COMMON_SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000)


@dataclass
class SpectrogramData:
    """Log-magnitude STFT spectrogram of a mono signal."""

    times_sec: np.ndarray
    frequencies_hz: np.ndarray
    db: np.ndarray  # shape (n_frequencies, n_frames), dB relative to the peak
    sample_rate: int
    n_fft: int
    hop_length: int


@dataclass
class CutoffEstimate:
    """Result of searching the average spectrum for a low-bandwidth rolloff edge."""

    cutoff_hz: float | None
    drop_db: float | None
    nyquist_hz: float
    cutoff_ratio: float | None
    passband_occupancy: float
    is_low_bandwidth: bool
    likely_source_sample_rate: int | None
    average_spectrum_db: np.ndarray = field(repr=False)


@dataclass
class ClipInspection:
    """Everything the dashboard needs to inspect one audio clip."""

    filename: str
    status: str  # "ok", "silent", "empty" or "error"
    message: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    duration_sec: float | None = None
    analyzed_sec: float | None = None
    spectrogram: SpectrogramData | None = None
    cutoff: CutoffEstimate | None = None


def _to_mono(audio: np.ndarray) -> np.ndarray:
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2:
        # soundfile returns (frames, channels); accept (channels, frames) too.
        axis = 1 if data.shape[1] <= data.shape[0] else 0
        data = data.mean(axis=axis)
    elif data.ndim != 1:
        raise ValueError("Audio must be a 1-D (mono) or 2-D (multi-channel) array")
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _choose_fft_size(num_samples: int, n_fft: int) -> int:
    """Shrink the FFT for very short clips so at least one full frame fits."""
    if num_samples >= n_fft:
        return n_fft
    size = 1 << int(np.floor(np.log2(max(num_samples, 2))))
    return int(max(16, min(n_fft, size)))


def compute_log_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_fft: int = DEFAULT_N_FFT,
    hop_length: int | None = None,
    top_db: float = 80.0,
) -> SpectrogramData:
    """Compute a log-magnitude STFT spectrogram in dB relative to its peak.

    Multi-channel audio is down-mixed to mono. ``n_fft`` is reduced for clips
    shorter than one FFT window. Values are clipped to ``[-top_db, 0]``.
    """
    import librosa

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if n_fft < 16:
        raise ValueError("n_fft must be at least 16")
    mono = _to_mono(audio)
    if mono.size == 0:
        raise ValueError("Audio clip is empty")

    fft_size = _choose_fft_size(mono.size, n_fft)
    hop = hop_length if hop_length and fft_size == n_fft else max(1, fft_size // 4)
    hop = max(1, int(hop))

    if mono.size < fft_size:
        # Zero-pad tiny clips so the FFT window always fits without warnings.
        mono = np.pad(mono, (0, fft_size - mono.size))
    stft = librosa.stft(mono, n_fft=fft_size, hop_length=hop, center=True)
    magnitude = np.abs(stft).astype(np.float64)
    peak = float(magnitude.max()) if magnitude.size else 0.0
    db = librosa.amplitude_to_db(magnitude, ref=peak if peak > 0 else 1.0, top_db=top_db)
    times = librosa.frames_to_time(np.arange(db.shape[1]), sr=sample_rate, hop_length=hop)
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=fft_size)
    return SpectrogramData(
        times_sec=np.asarray(times, dtype=np.float64),
        frequencies_hz=np.asarray(freqs, dtype=np.float64),
        db=np.asarray(db, dtype=np.float32),
        sample_rate=int(sample_rate),
        n_fft=int(fft_size),
        hop_length=hop,
    )


def _running_median(values: np.ndarray, size: int) -> np.ndarray:
    if size <= 1 or values.size == 0:
        return values.astype(np.float64)
    size = int(size) | 1  # odd window
    pad = size // 2
    padded = np.pad(values.astype(np.float64), pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    return np.median(windows, axis=-1)


def _guess_source_sample_rate(cutoff_hz: float, sample_rate: int) -> int | None:
    implied = 2.0 * cutoff_hz
    candidates = [rate for rate in COMMON_SAMPLE_RATES if rate < sample_rate]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda rate: abs(rate - implied))
    return nearest if abs(nearest - implied) <= 0.08 * nearest else None


def estimate_frequency_cutoff(
    spectrogram: SpectrogramData,
    min_drop_db: float = DEFAULT_MIN_DROP_DB,
    edge_window_hz: float = DEFAULT_EDGE_WINDOW_HZ,
    above_edge_db: float = DEFAULT_ABOVE_EDGE_DB,
    below_edge_db: float = DEFAULT_BELOW_EDGE_DB,
    low_bandwidth_ratio: float = DEFAULT_LOW_BANDWIDTH_RATIO,
    min_occupancy: float = DEFAULT_MIN_OCCUPANCY,
    occupancy_db: float = DEFAULT_OCCUPANCY_DB,
) -> CutoffEstimate:
    """Estimate the frequency where clip energy rolls off sharply, if any.

    The STFT power is averaged over time and converted to dB relative to the
    strongest bin. A candidate edge is a frequency where the median level in the
    window just below it exceeds the median level just above it by at least
    ``min_drop_db``, the level above is at most ``above_edge_db``, and the level
    below is at least ``below_edge_db``. The highest strong edge is reported.

    A clip is flagged as low-bandwidth when the edge lies below
    ``low_bandwidth_ratio`` of the Nyquist frequency and the band below the edge
    is broadly occupied (so isolated tones are not mistaken for upsampled audio).
    """
    freqs = spectrogram.frequencies_hz
    nyquist = float(spectrogram.sample_rate) / 2.0
    db_spec = spectrogram.db.astype(np.float64)
    if db_spec.size == 0 or freqs.size < 4:
        return CutoffEstimate(None, None, nyquist, None, 0.0, False, None, np.zeros(0))

    # Average power across frames (dB values -> power), then back to dB.
    power = np.mean(10.0 ** (db_spec / 10.0), axis=1)
    peak = float(power.max())
    if not np.isfinite(peak) or peak <= 1e-20:
        spectrum_db = np.full(freqs.shape, -120.0)
        return CutoffEstimate(None, None, nyquist, None, 0.0, False, None, spectrum_db)
    spectrum_db = 10.0 * np.log10(np.maximum(power, 1e-20) / peak)

    bin_hz = float(freqs[1] - freqs[0]) if freqs.size > 1 else nyquist
    window = max(2, round(edge_window_hz / bin_hz)) if bin_hz > 0 else 2
    smooth = _running_median(spectrum_db, window)

    n_bins = freqs.size
    candidates: list[tuple[float, float]] = []
    for i in range(window, n_bins - window + 1):
        below = float(np.median(smooth[max(0, i - window) : i]))
        above = float(np.median(smooth[i : i + window]))
        drop = below - above
        if drop >= min_drop_db and above <= above_edge_db and below >= below_edge_db:
            candidates.append((drop, float(freqs[i])))

    band = spectrum_db[freqs > 50.0]
    occupancy_all = float(np.mean(band > occupancy_db)) if band.size else 0.0
    if not candidates:
        return CutoffEstimate(None, None, nyquist, None, occupancy_all, False, None, spectrum_db)

    strongest = max(drop for drop, _ in candidates)
    strong = [(drop, freq) for drop, freq in candidates if drop >= strongest - 6.0]
    drop, cutoff = max(strong, key=lambda item: item[1])

    passband = spectrum_db[(freqs > 50.0) & (freqs <= cutoff)]
    occupancy = float(np.mean(passband > occupancy_db)) if passband.size else 0.0
    ratio = cutoff / nyquist if nyquist > 0 else None
    low_bandwidth = bool(
        ratio is not None and ratio < low_bandwidth_ratio and occupancy >= min_occupancy
    )
    source_rate = (
        _guess_source_sample_rate(cutoff, spectrogram.sample_rate) if low_bandwidth else None
    )
    return CutoffEstimate(
        cutoff_hz=round(cutoff, 1),
        drop_db=round(drop, 1),
        nyquist_hz=nyquist,
        cutoff_ratio=round(ratio, 3) if ratio is not None else None,
        passband_occupancy=round(occupancy, 3),
        is_low_bandwidth=low_bandwidth,
        likely_source_sample_rate=source_rate,
        average_spectrum_db=spectrum_db,
    )


def inspect_audio_clip(
    file_path: str | Path,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    n_fft: int = DEFAULT_N_FFT,
) -> ClipInspection:
    """Load a clip (mono or multi-channel) and compute its spectrogram and cutoff.

    Only the first ``max_seconds`` are analysed so long recordings stay fast.
    Missing, unreadable, empty, and silent files return a non-"ok" status with a
    message instead of raising.
    """
    path = Path(file_path)
    name = path.name
    if not path.is_file():
        return ClipInspection(name, "error", f"File not found: {name}")
    try:
        with sf.SoundFile(path) as handle:
            sample_rate = int(handle.samplerate)
            channels = int(handle.channels)
            total_frames = len(handle)
            limit = total_frames
            if max_seconds and max_seconds > 0 and sample_rate > 0:
                limit = min(total_frames, int(max_seconds * sample_rate))
            data = handle.read(limit, dtype="float32", always_2d=True)
    except (sf.SoundFileError, OSError, ValueError) as exc:
        return ClipInspection(name, "error", f"Could not read {name}: {exc}")

    duration = round(total_frames / sample_rate, 3) if sample_rate > 0 else 0.0
    if data.shape[0] == 0 or sample_rate <= 0:
        return ClipInspection(
            name, "empty", "Clip contains no audio samples.", sample_rate, channels, duration, 0.0
        )

    mono = _to_mono(data)
    analyzed = round(mono.size / sample_rate, 3)
    if float(np.max(np.abs(mono))) < SILENCE_PEAK:
        return ClipInspection(
            name,
            "silent",
            "Clip is silent, so no frequency cutoff can be estimated.",
            sample_rate,
            channels,
            duration,
            analyzed,
        )

    spectrogram = compute_log_spectrogram(mono, sample_rate, n_fft=n_fft)
    cutoff = estimate_frequency_cutoff(spectrogram)
    message = None
    if analyzed < duration:
        message = f"Analysed the first {analyzed:.1f} s of {duration:.1f} s."
    return ClipInspection(
        filename=name,
        status="ok",
        message=message,
        sample_rate=sample_rate,
        channels=channels,
        duration_sec=duration,
        analyzed_sec=analyzed,
        spectrogram=spectrogram,
        cutoff=cutoff,
    )


def build_spectrogram_figure(
    inspection: ClipInspection,
    max_time_bins: int = 600,
    max_freq_bins: int = 513,
):
    """Build an interactive Plotly heatmap of the log-magnitude spectrogram."""
    import plotly.graph_objects as go

    if inspection.spectrogram is None:
        raise ValueError("Inspection has no spectrogram to plot")
    spec = inspection.spectrogram
    db = spec.db
    times = spec.times_sec
    freqs = spec.frequencies_hz

    time_step = max(1, int(np.ceil(db.shape[1] / max_time_bins)))
    freq_step = max(1, int(np.ceil(db.shape[0] / max_freq_bins)))
    if time_step > 1 or freq_step > 1:
        # Max-pool so narrow features survive downsampling.
        rows = db.shape[0] // freq_step
        cols = db.shape[1] // time_step
        trimmed = db[: rows * freq_step, : cols * time_step]
        db = trimmed.reshape(rows, freq_step, cols, time_step).max(axis=(1, 3))
        freqs = freqs[: rows * freq_step : freq_step]
        times = times[: cols * time_step : time_step]

    figure = go.Figure(
        data=go.Heatmap(
            x=np.round(times, 3),
            y=np.round(freqs, 1),
            z=np.round(db, 1),
            colorscale="Magma",
            zmin=-80,
            zmax=0,
            colorbar={"title": "dB"},
            hovertemplate="Time %{x:.2f} s<br>Frequency %{y:.0f} Hz<br>%{z:.1f} dB<extra></extra>",
        )
    )
    cutoff = inspection.cutoff
    if cutoff is not None and cutoff.cutoff_hz is not None:
        figure.add_hline(
            y=cutoff.cutoff_hz,
            line_dash="dash",
            line_color="cyan" if cutoff.is_low_bandwidth else "white",
            annotation_text=f"Cutoff ~{cutoff.cutoff_hz:.0f} Hz",
            annotation_position="top left",
        )
    figure.update_layout(
        title=f"Log-magnitude spectrogram: {inspection.filename}",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        margin={"l": 60, "r": 20, "t": 50, "b": 50},
    )
    return figure


def describe_cutoff(inspection: ClipInspection) -> str:
    """Return a short human-readable verdict for an inspected clip."""
    if inspection.status != "ok" or inspection.cutoff is None:
        return inspection.message or "Clip could not be analysed."
    cutoff = inspection.cutoff
    nyquist = cutoff.nyquist_hz
    if cutoff.cutoff_hz is None:
        return (
            f"No sharp high-frequency rolloff detected; energy extends toward the "
            f"Nyquist frequency ({nyquist:.0f} Hz)."
        )
    if cutoff.is_low_bandwidth:
        text = (
            f"Low-bandwidth rolloff detected at ~{cutoff.cutoff_hz:.0f} Hz "
            f"({cutoff.cutoff_ratio:.0%} of the {nyquist:.0f} Hz Nyquist frequency)."
        )
        if cutoff.likely_source_sample_rate:
            text += (
                f" This is consistent with ~{cutoff.likely_source_sample_rate} Hz audio "
                f"upsampled to {inspection.sample_rate} Hz."
            )
        return text
    return (
        f"Spectral edge at ~{cutoff.cutoff_hz:.0f} Hz, close to the Nyquist frequency "
        f"({nyquist:.0f} Hz); not flagged as low-bandwidth."
    )


def list_audio_clips(audio_dir: str | Path, limit: int | None = None) -> list[Path]:
    """Return supported audio clips under ``audio_dir`` in sorted relative-path order."""
    directory = Path(audio_dir)
    if not directory.is_dir():
        return []
    clips = sorted(
        (
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_INSPECTION_EXTENSIONS
        ),
        key=lambda p: p.relative_to(directory).as_posix(),
    )
    if limit is not None and limit >= 0:
        clips = clips[:limit]
    return clips
