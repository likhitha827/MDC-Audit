"""Select audited, flagged WAV clips for on-demand Streamlit playback."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mdc_audit.auditor import AudioFileMetrics


MAX_PREVIEW_BYTES = 20 * 1024 * 1024


@dataclass(frozen=True)
class FlaggedWavClip:
    """A uniquely matched audited WAV file and the reasons it was flagged."""

    path: Path
    relative_name: str
    reasons: tuple[str, ...]


def list_flagged_wav_clips(
    audio_dir: Path | None,
    file_metrics: Sequence[AudioFileMetrics],
    silence_threshold: float,
) -> list[FlaggedWavClip]:
    """Match flagged metrics to WAV files without guessing at duplicate basenames.

    The audit records only filenames, not relative paths. If two files share a
    basename, neither is offered: choosing one would risk playing the wrong clip.
    """
    if audio_dir is None or not audio_dir.is_dir():
        return []

    root = audio_dir.resolve()
    paths = [
        path
        for path in audio_dir.rglob("*")
        if path.suffix.lower() == ".wav"
        and path.is_file()
        and path.resolve().is_relative_to(root)
    ]
    paths_by_rel = {path.relative_to(audio_dir).as_posix(): path for path in paths}
    path_counts = Counter(path.name for path in paths)
    unique_paths = {path.name: path for path in paths if path_counts[path.name] == 1}
    matches: list[FlaggedWavClip] = []

    for metric in file_metrics:
        reasons = []
        if metric.is_clipped:
            reasons.append("Clipping")
        if metric.silence_ratio >= silence_threshold:
            reasons.append("High silence")
        rel_path = getattr(metric, "relative_path", None)
        path = paths_by_rel.get(rel_path) if rel_path else unique_paths.get(metric.filename)
        if reasons and path is not None:
            matches.append(
                FlaggedWavClip(
                    path=path,
                    relative_name=path.relative_to(audio_dir).as_posix(),
                    reasons=tuple(reasons),
                )
            )
    return matches


def read_wav_preview(path: Path, max_bytes: int = MAX_PREVIEW_BYTES) -> bytes:
    """Load the selected WAV only; reject missing, oversized or invalid content."""
    with path.open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("WAV file exceeds the 20 MB preview limit.")
    if payload[:4] not in {b"RIFF", b"RF64"} or payload[8:12] != b"WAVE":
        raise ValueError("The selected file is not a valid WAV container.")
    return payload
