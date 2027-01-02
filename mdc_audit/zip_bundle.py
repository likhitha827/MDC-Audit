"""Safe ZIP dataset bundle extraction and discovery for Streamlit uploads."""

from __future__ import annotations

import shutil
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import IO

from mdc_audit.spectrum import SUPPORTED_INSPECTION_EXTENSIONS

AUDIO_EXTENSIONS = SUPPORTED_INSPECTION_EXTENSIONS | {".mp3", ".ogg", ".flac", ".m4a", ".opus", ".aac"}
MAX_ZIP_ENTRIES = 50_000
MAX_ZIP_UNCOMPRESSED_BYTES = 500 * 1024 * 1024  # 500 MiB safety cap
CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class ZipBundlePaths:
    """Resolved locations inside an extracted ZIP dataset directory."""

    root_dir: Path
    metadata_path: Path | None
    audio_dir: Path | None
    extracted_files: int


def _is_ignored_entry(rel_posix: str) -> bool:
    parts = PurePosixPath(rel_posix).parts
    if not parts:
        return True
    if "__MACOSX" in parts:
        return True
    name = parts[-1]
    return name in {".DS_Store", "Thumbs.db", "desktop.ini"} or name.startswith("._")


def _validate_member_path(member_name: str, dest_root: Path) -> Path:
    if not member_name or "\x00" in member_name:
        raise ValueError(f"Unsafe ZIP entry path: {member_name!r}")

    normalized = member_name.replace("\\", "/")
    if normalized.startswith("/"):
        raise ValueError(f"Unsafe absolute ZIP entry path: {member_name!r}")

    posix_path = PurePosixPath(normalized)
    if not posix_path.parts:
        raise ValueError(f"Empty ZIP entry path: {member_name!r}")
    if ":" in posix_path.parts[0]:
        raise ValueError(f"Unsafe drive-qualified ZIP entry path: {member_name!r}")
    if any(part == ".." for part in posix_path.parts):
        raise ValueError(f"Unsafe traversal in ZIP entry path: {member_name!r}")

    clean_parts = [part for part in posix_path.parts if part not in ("", ".")]
    if not clean_parts:
        raise ValueError(f"Empty ZIP entry path: {member_name!r}")

    target = (dest_root / Path(*clean_parts)).resolve()
    resolved_root = dest_root.resolve()
    if not target.is_relative_to(resolved_root):
        raise ValueError(f"ZIP entry escapes destination directory: {member_name!r}")
    return target


def _discover_bundle_paths(extract_root: Path) -> tuple[Path | None, Path | None]:
    candidates = [p for p in sorted(extract_root.rglob("*")) if p.is_file()]
    if not candidates:
        return None, None

    # Prefer validated.tsv, then any .tsv/.csv ordered shallowest-first.
    tsv_csv = [p for p in candidates if p.suffix.lower() in {".tsv", ".csv"}]
    tsv_csv.sort(key=lambda p: (0 if p.name.lower() == "validated.tsv" else 1, len(p.parts), p.as_posix()))
    metadata_path = tsv_csv[0] if tsv_csv else None

    audio_files = [p for p in candidates if p.suffix.lower() in AUDIO_EXTENSIONS]
    audio_dir: Path | None = None
    if audio_files:
        if metadata_path is not None and (metadata_path.parent / "clips").is_dir():
            audio_dir = metadata_path.parent / "clips"
        elif (extract_root / "clips").is_dir():
            audio_dir = extract_root / "clips"
        else:
            parents = {p.parent for p in audio_files}
            if len(parents) == 1:
                audio_dir = next(iter(parents))
            else:
                audio_dir = metadata_path.parent if metadata_path is not None else extract_root

    return metadata_path, audio_dir


def safe_extract_zip_bundle(
    zip_source: str | Path | IO[bytes],
    dest_dir: str | Path,
    *,
    max_entries: int = MAX_ZIP_ENTRIES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
) -> ZipBundlePaths:
    """Safely extract a dataset ZIP archive into ``dest_dir`` and locate metadata/audio.

    Rejects path traversal (``..`` / absolute paths / drive prefixes / resolution escape),
    symlink members, corrupt archives, excessive file counts, and decompressed payloads
    exceeding ``max_uncompressed_bytes``.
    """
    dest_root = Path(dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    extracted_files = 0
    total_bytes = 0

    try:
        with zipfile.ZipFile(zip_source) as archive:
            infos = archive.infolist()
            if len(infos) > max_entries:
                raise ValueError(
                    f"ZIP archive contains {len(infos)} entries, exceeding the limit of {max_entries}."
                )

            for info in infos:
                if _is_ignored_entry(info.filename.replace("\\", "/")):
                    continue

                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise ValueError(f"Symlink entries are not permitted in ZIP archives: {info.filename!r}")

                target = _validate_member_path(info.filename, dest_root)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                total_bytes += max(0, info.file_size)
                if total_bytes > max_uncompressed_bytes:
                    raise ValueError(
                        f"ZIP archive exceeds maximum uncompressed size ({max_uncompressed_bytes} bytes)."
                    )

                target.parent.mkdir(parents=True, exist_ok=True)
                written = 0
                with archive.open(info, "r") as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        written += len(chunk)
                        if total_bytes - max(0, info.file_size) + written > max_uncompressed_bytes:
                            raise ValueError(
                                f"ZIP archive exceeds maximum uncompressed size ({max_uncompressed_bytes} bytes)."
                            )
                        dst.write(chunk)
                # Guard against understated ZIP header file_size values
                total_bytes = total_bytes - max(0, info.file_size) + written
                extracted_files += 1
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid or corrupted ZIP archive.") from exc
    except Exception:
        shutil.rmtree(dest_root, ignore_errors=True)
        dest_root.mkdir(parents=True, exist_ok=True)
        raise

    metadata_path, audio_dir = _discover_bundle_paths(dest_root)
    if metadata_path is None and audio_dir is None:
        raise ValueError(
            "ZIP archive must contain a metadata file (`validated.tsv`, `.tsv`, or `.csv`) and/or supported audio clips."
        )

    return ZipBundlePaths(
        root_dir=dest_root,
        metadata_path=metadata_path,
        audio_dir=audio_dir,
        extracted_files=extracted_files,
    )
