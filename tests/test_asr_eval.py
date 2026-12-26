"""Unit and CLI tests for deterministic ASR WER/CER evaluation (`mdc-audit eval`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from mdc_audit import auditor, cli

runner = CliRunner()


def test_levenshtein_distance_covers_standard_and_edge_cases() -> None:
    assert auditor.levenshtein_distance("", "") == 0
    assert auditor.levenshtein_distance([], ["a", "b"]) == 2
    assert auditor.levenshtein_distance(["a", "b", "c"], []) == 3
    assert auditor.levenshtein_distance(["the", "cat", "sat"], ["the", "cat", "sat"]) == 0
    assert auditor.levenshtein_distance(["cat"], ["the", "big", "cat", "sat"]) == 3
    assert auditor.levenshtein_distance("kitten", "sitting") == 3
    assert auditor.levenshtein_distance("flaw", "lawn") == 2


def test_normalize_asr_text_preserves_scripts_and_separates_punctuation() -> None:
    assert auditor.normalize_asr_text(None) == ""
    assert auditor.normalize_asr_text(float("nan")) == ""
    assert auditor.normalize_asr_text("Hello,   World! (v2)") == "hello world v2"
    assert auditor.normalize_asr_text("state-of-the-art") == "state of the art"
    # Indic combining vowel marks remain intact while Devanagari danda punctuation strips.
    assert auditor.normalize_asr_text("नमस्ते, दुनिया।") == "नमस्ते दुनिया"


def test_compute_wer_cer_respects_normalize_flag() -> None:
    normalized = auditor.compute_wer_cer("Hello, world!", "hello world", normalize=True)
    assert normalized["word_edits"] == 0
    assert normalized["wer"] == 0.0
    assert normalized["char_edits"] == 0
    assert normalized["cer"] == 0.0

    raw = auditor.compute_wer_cer("Hello, world!", "hello world", normalize=False)
    assert raw["word_edits"] == 2
    assert raw["wer"] == 1.0
    assert raw["char_edits"] == 3

    both_empty = auditor.compute_wer_cer("", "   ")
    assert both_empty["wer"] == 0.0 and both_empty["cer"] == 0.0

    empty_ref = auditor.compute_wer_cer("", "extra word")
    assert empty_ref["wer"] == 1.0 and empty_ref["word_edits"] == 2


def test_evaluate_asr_predictions_micro_averages_and_orders_worst() -> None:
    gt = pd.DataFrame(
        {
            "path": ["a.wav", "b.wav", "c.wav", "d.wav"],
            "sentence": [
                "one two three four",  # 4 words, exact match -> 0 word edits
                "alpha beta",          # 2 words -> 1 sub -> wer 0.5
                "hello",               # 1 word -> 2 edits (ins + sub) -> wer 2.0
                "missing pred",        # missing from predictions
            ],
        }
    )
    preds = pd.DataFrame(
        {
            "path": ["a.wav", "b.wav", "c.wav", "extra.wav"],
            "prediction": [
                "One, two three four.",
                "alpha gamma",
                "hi there",
                "unused",
            ],
        }
    )

    result = auditor.evaluate_asr_predictions(gt, preds, top_k=10)
    assert result.total_ground_truth == 4
    assert result.total_predictions == 4
    assert result.matched_clips == 3
    assert result.missing_predictions == 1
    assert result.unmatched_predictions == 1
    assert result.exact_matches == 1
    # Micro-average: 3 total edits / 7 total ref words (not average of 0, 0.5, 2.0).
    assert result.total_word_edits == 3
    assert result.total_ref_words == 7
    assert result.wer == round(3 / 7, 4)
    assert [sample.path for sample in result.worst_examples] == ["c.wav", "b.wav"]
    assert len(result.warnings) == 2

    top_one = auditor.evaluate_asr_predictions(gt, preds, top_k=1)
    assert [sample.path for sample in top_one.worst_examples] == ["c.wav"]

    zero_examples = auditor.evaluate_asr_predictions(gt, preds, top_k=0)
    assert zero_examples.worst_examples == []


def test_evaluate_asr_predictions_supports_spontaneous_and_hf_aliases() -> None:
    gt = pd.DataFrame(
        {
            "audio_file": ["clip1.wav", "clip2.wav"],
            "transcription": ["good morning", "NA"],
        }
    )
    preds = pd.DataFrame(
        {
            "file_name": ["clip1.wav", "clip2.wav"],
            "hypothesis": ["good morning", "NA"],
        }
    )
    result = auditor.evaluate_asr_predictions(gt, preds)
    assert result.matched_clips == 2
    assert result.exact_matches == 2
    assert result.wer == 0.0
    assert result.cer == 0.0
    assert result.worst_examples == []


def test_evaluate_asr_predictions_rejects_invalid_inputs() -> None:
    gt = pd.DataFrame({"path": ["a.wav"], "sentence": ["hello"]})
    preds = pd.DataFrame({"path": ["a.wav"], "prediction": ["hello"]})

    with pytest.raises(ValueError, match="--top-k"):
        auditor.evaluate_asr_predictions(gt, preds, top_k=-1)

    with pytest.raises(ValueError, match="Ground truth metadata"):
        auditor.evaluate_asr_predictions(pd.DataFrame({"path": ["a.wav"]}), preds)

    with pytest.raises(ValueError, match="Predictions must contain"):
        auditor.evaluate_asr_predictions(gt, pd.DataFrame({"path": ["a.wav"]}))

    with pytest.raises(ValueError, match="Duplicate clip path"):
        auditor.evaluate_asr_predictions(
            gt,
            pd.DataFrame({"path": ["a.wav", "a.wav"], "prediction": ["one", "two"]}),
        )

    with pytest.raises(ValueError, match="No overlapping clip paths"):
        auditor.evaluate_asr_predictions(
            gt,
            pd.DataFrame({"path": ["other.wav"], "prediction": ["hello"]}),
        )


def test_eval_cli_markdown_json_and_csv_outputs(tmp_path: Path) -> None:
    gt_path = tmp_path / "validated.tsv"
    gt_path.write_text(
        "path\tsentence\n"
        "clip1.wav\tHello world!\n"
        "clip2.wav\tNA\n"
        "clip3.wav\tpipe | ref\n",
        encoding="utf-8",
    )
    pred_path = tmp_path / "predictions.csv"
    with pred_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "prediction"])
        writer.writerow(["clip1.wav", "hello world"])
        writer.writerow(["clip2.wav", "NA"])
        writer.writerow(["clip3.wav", "wrong ref"])

    md_res = runner.invoke(
        cli.app,
        ["eval", "--ground-truth", str(gt_path), "--predictions", str(pred_path)],
    )
    assert md_res.exit_code == 0, md_res.output
    assert "# MDC ASR Evaluation Report" in md_res.stdout
    assert "clip3.wav" in md_res.stdout
    assert "pipe \\| ref" in md_res.stdout
    assert "Exact Matches:** 2" in md_res.stdout

    json_out = tmp_path / "reports" / "eval.json"
    json_res = runner.invoke(
        cli.app,
        [
            "eval",
            "-g",
            str(gt_path),
            "-p",
            str(pred_path),
            "-o",
            str(json_out),
            "--quiet",
            "--no-normalize",
        ],
    )
    assert json_res.exit_code == 0, json_res.output
    assert json_res.stdout == ""
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["matched_clips"] == 3
    assert payload["exact_matches"] == 1  # clip1 differs on case/punctuation without normalization
    # Without normalization, clip1.wav has 2/2 word edits (WER 1.0) vs clip3.wav 2/3 (WER 0.6667).
    assert [item["path"] for item in payload["worst_examples"]] == ["clip1.wav", "clip3.wav"]

    csv_res = runner.invoke(
        cli.app,
        [
            "eval",
            "-g",
            str(gt_path),
            "-p",
            str(pred_path),
            "--format",
            "csv",
            "--top-k",
            "1",
        ],
    )
    assert csv_res.exit_code == 0, csv_res.output
    rows = list(csv.reader(csv_res.stdout.splitlines()))
    assert rows[0][0] == "section"
    worst_rows = [row for row in rows if row and row[0] == "worst_example"]
    assert len(worst_rows) == 1
    assert worst_rows[0][1] == "clip3.wav"


def test_eval_cli_parquet_ground_truth_and_error_handling(tmp_path: Path) -> None:
    gt_parquet = tmp_path / "gt.parquet"
    pd.DataFrame({"file_name": ["a.wav"], "text": ["clean speech"]}).to_parquet(
        gt_parquet, engine="pyarrow", index=False
    )
    pred_tsv = tmp_path / "preds.tsv"
    pred_tsv.write_text("path\tprediction\na.wav\tclean speech\n", encoding="utf-8")

    ok = runner.invoke(
        cli.app,
        ["eval", "--ground-truth", str(gt_parquet), "--predictions", str(pred_tsv), "--format", "json"],
    )
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.stdout)["exact_matches"] == 1

    bad_format = runner.invoke(
        cli.app,
        ["eval", "-g", str(gt_parquet), "-p", str(pred_tsv), "--format", "html"],
    )
    assert bad_format.exit_code == 2

    bad_topk = runner.invoke(
        cli.app,
        ["eval", "-g", str(gt_parquet), "-p", str(pred_tsv), "--top-k", "-2"],
    )
    assert bad_topk.exit_code == 2

    no_overlap = tmp_path / "other.csv"
    no_overlap.write_text("path,prediction\nmissing.wav,hi\n", encoding="utf-8")
    err = runner.invoke(
        cli.app,
        ["eval", "-g", str(gt_parquet), "-p", str(no_overlap)],
    )
    assert err.exit_code == 1
    assert "Evaluation failed" in err.output
