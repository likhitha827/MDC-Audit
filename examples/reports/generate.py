"""Generate a report from a small, deterministic Common Voice subset."""

import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, help="Locale folder with validated.tsv and clips/")
    parser.add_argument("locale", choices=["ht", "ve", "xh"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    with (args.dataset_dir / "validated.tsv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        columns = reader.fieldnames
        if not columns or "path" not in columns:
            parser.error("validated.tsv must have a path column")
        selected = {}
        for row in reader:
            name = row["path"]
            if not name or "/" in name or "\\" in name or Path(name).suffix.lower() != ".mp3":
                continue
            if (args.dataset_dir / "clips" / name).is_file():
                selected.setdefault(name, row)

    names = sorted(selected)[:20]
    if not names:
        parser.error("no validated MP3 files found")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        clips = root / "clips"
        clips.mkdir()
        metadata = root / "validated.tsv"
        with metadata.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=columns, delimiter="\t")
            writer.writeheader()
            for name in names:
                writer.writerow(selected[name])
                shutil.copyfile(args.dataset_dir / "clips" / name, clips / name)
        subprocess.run(
            [
                "mdc-audit", "run", "--metadata", str(metadata), "--audio-dir", str(clips),
                "--name", f"Common Voice Scripted Speech 28.0 ({args.locale}), sample",
                "--license", "CC0-1.0", "--max-files", str(len(names)),
                "--format", "markdown", "--output", str(args.output),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
