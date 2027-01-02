"""Tests for safe ZIP dataset bundle extraction and validation."""

from __future__ import annotations

import io
import stat
import zipfile
from pathlib import Path

import pytest

from mdc_audit.auditor import audit_audio_directory, audit_metadata, load_metadata_tsv
from mdc_audit.sample_data import create_sample_dataset
from mdc_audit.zip_bundle import _validate_member_path, safe_extract_zip_bundle


def _zip_directory(source_dir: Path, prefix: str = "") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(source_dir).as_posix()
                arcname = f"{prefix}/{rel}" if prefix else rel
                zf.write(file_path, arcname)
    return buf.getvalue()


def test_safe_extract_zip_bundle_runs_full_metadata_and_audio_audit(tmp_path: Path) -> None:
    src = tmp_path / "src"
    create_sample_dataset(src, num_clips=4)
    raw_zip = _zip_directory(src, prefix="my_dataset")

    dest = tmp_path / "extracted"
    bundle = safe_extract_zip_bundle(io.BytesIO(raw_zip), dest)

    assert bundle.metadata_path == dest / "my_dataset" / "validated.tsv"
    assert bundle.audio_dir == dest / "my_dataset" / "clips"
    assert bundle.extracted_files == 5

    meta_df = load_metadata_tsv(bundle.metadata_path)
    meta_res = audit_metadata(meta_df)
    audio_res = audit_audio_directory(bundle.audio_dir, metadata=meta_df)
    assert meta_res.total_clips == 4
    assert audio_res.files_scanned == 4


def test_safe_extract_zip_bundle_ignores_macosx_junk(tmp_path: Path) -> None:
    src = tmp_path / "src"
    create_sample_dataset(src, num_clips=2)
    buf = io.BytesIO(_zip_directory(src))
    with zipfile.ZipFile(buf, "a") as zf:
        zf.writestr("__MACOSX/._validated.tsv", b"junk")
        zf.writestr(".DS_Store", b"junk")
    buf.seek(0)

    bundle = safe_extract_zip_bundle(buf, tmp_path / "out")
    assert bundle.metadata_path is not None
    assert bundle.audio_dir is not None
    assert not (tmp_path / "out" / "__MACOSX").exists()
    assert not (tmp_path / "out" / ".DS_Store").exists()


@pytest.mark.parametrize(
    "bad_entry",
    [
        "../../outside.txt",
        "clips/../../evil.wav",
        "/etc/passwd",
        "C:\\windows\\system32\\cmd.exe",
    ],
)
def test_safe_extract_zip_bundle_rejects_zip_slip_paths(tmp_path: Path, bad_entry: str) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("validated.tsv", "path\tclient_id\n")
        zf.writestr(bad_entry, "pwned")
    buf.seek(0)

    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract_zip_bundle(buf, tmp_path / "out")
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extract_zip_bundle_rejects_symlink_entries(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("clips/link.wav")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    buf.seek(0)

    with pytest.raises(ValueError, match="Symlink"):
        safe_extract_zip_bundle(buf, tmp_path / "out")


def test_safe_extract_zip_bundle_rejects_oversized_and_corrupt_archives(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("validated.tsv", "x" * 2048)
    buf.seek(0)

    with pytest.raises(ValueError, match="maximum uncompressed size"):
        safe_extract_zip_bundle(buf, tmp_path / "out", max_uncompressed_bytes=512)

    with pytest.raises(ValueError, match="Invalid or corrupted ZIP"):
        safe_extract_zip_bundle(io.BytesIO(b"not a zip archive"), tmp_path / "out2")


def test_safe_extract_zip_bundle_requires_metadata_or_audio(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("notes/readme.txt", "hello")
    buf.seek(0)

    with pytest.raises(ValueError, match="must contain"):
        safe_extract_zip_bundle(buf, tmp_path / "out")


@pytest.mark.parametrize("empty_member", [".", "./", "./."])
def test_validate_member_path_rejects_dot_only_paths_with_value_error(
    tmp_path: Path, empty_member: str
) -> None:
    with pytest.raises(ValueError, match="Empty ZIP entry path"):
        _validate_member_path(empty_member, tmp_path)
