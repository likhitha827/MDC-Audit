"""Dataset card metadata and export regressions."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from mdc_audit.auditor import AudioAuditResult, audit_metadata, generate_dataset_card
from mdc_audit.cli import app


def frontmatter(card):
    opening, header, _body = card.split("---\n", 2)
    assert opening == ""
    return {
        key: json.loads(value)
        for key, value in (line.split(": ", 1) for line in header.splitlines())
    }


@pytest.mark.parametrize(
    "count, category", [(999, "n<1K"), (1000, "1K<n<10K"), (1000000, "1M<n<10M")]
)
def test_card_metadata(count, category):
    meta = audit_metadata(pd.DataFrame({"gender": ["female"], "sentence": ["hello"]}))
    meta.total_clips = count
    audio = AudioAuditResult(2, 3.5, 1.75, {16000: 2}, 1, 0)
    card = generate_dataset_card("Speech", meta, audio, "CC-BY-4.0", "ta, no, ta")
    assert frontmatter(card) == {
        "license": "cc-by-4.0",
        "language": ["ta", "no"],
        "size_categories": [category],
    }
    assert "## Demographic Balance" in card and "female" in card
    assert "## Audio Health" in card and "Clipped files: 1" in card


def test_partial_scan_and_escaping():
    audio = AudioAuditResult(1, 2, 2, {}, 0, 0, warnings=["<b>warning</b>"])
    card = generate_dataset_card("Test\n# heading", audio=audio, language='no\n---\nkey: "x"')
    assert frontmatter(card)["size_categories"] == []
    assert frontmatter(card)["language"] == ['no\n---\nkey: "x"']
    assert "Metadata was not audited" in card
    assert "&lt;b&gt;warning" in card and "\n# heading" not in card


def test_cli_card(tmp_path):
    source = tmp_path / "metadata.tsv"
    source.write_text("path\tsentence\na.wav\thello\n", encoding="utf-8")
    output = tmp_path / "DATASET_CARD.md"
    args = ["run", "-m", str(source), "--format", "card", "--language", "ta", "-o", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    card = output.read_text(encoding="utf-8")
    assert frontmatter(card) == {
        "license": "unknown",
        "language": ["ta"],
        "size_categories": ["n<1K"],
    }
    assert "Audio was not audited" in card
