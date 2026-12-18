"""Offline unit tests for src.metrics (synthetic examples, no model inference)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.metrics import (
    EvaluationError,
    RougeConfig,
    compute_rouge_scores,
    evaluate_pilot_comparison,
    verify_map_reduce_equivalence,
)


def test_rouge_identical_texts_return_all_ones() -> None:
    text = "The quick brown fox jumps over the lazy dog."
    res = compute_rouge_scores(reference_text=text, candidate_text=text)
    for metric in ("rouge1", "rouge2", "rougeL"):
        assert res["scores"][metric]["precision"] == 1.0
        assert res["scores"][metric]["recall"] == 1.0
        assert res["scores"][metric]["f1"] == 1.0
    assert res["length_ratio_cand_to_ref"] == 1.0
    assert res["rouge_config"]["rouge_l_variant"] == "standard_rougeL_not_rougeLsum"


def test_rouge_disjoint_texts_return_all_zeros() -> None:
    res = compute_rouge_scores(
        reference_text="alpha beta gamma delta",
        candidate_text="one two three four",
    )
    for metric in ("rouge1", "rouge2", "rougeL"):
        assert res["scores"][metric]["precision"] == 0.0
        assert res["scores"][metric]["recall"] == 0.0
        assert res["scores"][metric]["f1"] == 0.0


def test_rouge_known_partial_overlap_precision_recall_f1() -> None:
    # Reference: 4 tokens ["cat", "sat", "on", "mat"]
    # Candidate: 2 tokens ["cat", "sat"]
    # ROUGE-1: overlap=2 -> P=2/2=1.0, R=2/4=0.5, F1=2*(1*0.5)/1.5=0.666667
    # ROUGE-2: ref bigrams=3, cand bigrams=1, overlap=1 -> P=1.0, R=1/3=0.333333, F1=0.5
    # ROUGE-L: LCS=2 -> P=1.0, R=0.5, F1=0.666667
    res = compute_rouge_scores(
        reference_text="cat sat on mat",
        candidate_text="cat sat",
        config=RougeConfig(use_stemmer=False),
    )
    assert res["scores"]["rouge1"]["precision"] == pytest.approx(1.0)
    assert res["scores"]["rouge1"]["recall"] == pytest.approx(0.5)
    assert res["scores"]["rouge1"]["f1"] == pytest.approx(2 / 3, abs=1e-5)

    assert res["scores"]["rouge2"]["precision"] == pytest.approx(1.0)
    assert res["scores"]["rouge2"]["recall"] == pytest.approx(1 / 3, abs=1e-5)
    assert res["scores"]["rouge2"]["f1"] == pytest.approx(0.5)

    assert res["scores"]["rougeL"]["precision"] == pytest.approx(1.0)
    assert res["scores"]["rougeL"]["recall"] == pytest.approx(0.5)
    assert res["scores"]["rougeL"]["f1"] == pytest.approx(2 / 3, abs=1e-5)


@pytest.mark.parametrize(
    "ref,cand",
    [
        ("", "valid"),
        ("   ", "valid"),
        ("valid", ""),
        ("valid", "   "),
    ],
)
def test_rouge_rejects_empty_inputs(ref: str, cand: str) -> None:
    with pytest.raises(EvaluationError):
        compute_rouge_scores(reference_text=ref, candidate_text=cand)


def test_evaluate_pilot_comparison_reproducible_and_rejects_failed_run(tmp_path: Path) -> None:
    ref_path = tmp_path / "data/references/the_brothers_karamazov_book1_summary.txt"
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text("Synthetic reference summary about Alyosha and Fyodor.", encoding="utf-8")

    ok_dir = tmp_path / "experiments/exp_ok"
    ok_dir.mkdir(parents=True)
    (ok_dir / "baseline_result.json").write_text(
        json.dumps(
            {
                "experiment_id": "exp_ok",
                "dataset_name": "book1",
                "source_sha256": "abc",
                "completed_at_utc": "2026-12-12T00:00:00Z",
                "status": "completed",
                "truncation": {
                    "token_coverage_percent": 15.0,
                    "supplied_prefix_tokens": 150,
                    "total_source_tokens": 1000,
                },
                "response": {"eval_duration_ns": 1_000_000_000, "done_reason": "stop"},
                "final_summary": {
                    "text": "Synthetic candidate summary about Alyosha and Fyodor.",
                    "word_count": 7,
                    "token_count": 10,
                },
                "totals": {
                    "total_prompt_eval_tokens": 200,
                    "total_generated_tokens": 10,
                    "total_duration_seconds": 1.5,
                },
            }
        ),
        encoding="utf-8",
    )

    r1 = evaluate_pilot_comparison(
        dataset_name="book1",
        methods=[("baseline", ok_dir)],
        base_dir=tmp_path,
        frozen_manifest_path=tmp_path / "frozen.json",
        json_output_path=tmp_path / "out.json",
        csv_output_path=tmp_path / "out.csv",
    )
    r2 = evaluate_pilot_comparison(
        dataset_name="book1",
        methods=[("baseline", ok_dir)],
        base_dir=tmp_path,
        frozen_manifest_path=tmp_path / "frozen.json",
        json_output_path=tmp_path / "out.json",
        csv_output_path=tmp_path / "out.csv",
    )
    assert r1["results"] == r2["results"]
    # Ensure reference text is NOT leaked into JSON/CSV outputs
    assert "Synthetic reference summary" not in (tmp_path / "out.json").read_text(encoding="utf-8")
    assert "Synthetic reference summary" not in (tmp_path / "out.csv").read_text(encoding="utf-8")

    # Failed experiment must be rejected explicitly
    bad_dir = tmp_path / "experiments/exp_failed"
    bad_dir.mkdir(parents=True)
    (bad_dir / "baseline_result.json").write_text(
        json.dumps({"experiment_id": "exp_failed", "status": "failed"}),
        encoding="utf-8",
    )
    with pytest.raises(EvaluationError, match="not completed"):
        evaluate_pilot_comparison(
            dataset_name="book1",
            methods=[("bad", bad_dir)],
            base_dir=tmp_path,
            frozen_manifest_path=tmp_path / "frozen.json",
            json_output_path=tmp_path / "out.json",
            csv_output_path=tmp_path / "out.csv",
        )


def test_verify_map_reduce_equivalence_detects_mismatch(tmp_path: Path) -> None:
    book1 = tmp_path / "data/documents/the_brothers_karamazov_book1.txt"
    book1.parent.mkdir(parents=True, exist_ok=True)
    book1.write_text("Synthetic source.", encoding="utf-8")

    exp_dir = tmp_path / "experiments/exp_c"
    exp_dir.mkdir(parents=True)
    (exp_dir / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "experiment_id": "exp_c",
                "status": "completed",
                "fingerprints": {
                    "source_sha256": "wrong",
                    "model_tag": "m",
                    "model_digest": "d",
                    "prompts_fingerprint": "p",
                    "implementation_fingerprint": "i",
                    "config": {"chunk_token_budget": 2560},
                },
            }
        ),
        encoding="utf-8",
    )
    (exp_dir / "final_result.json").write_text("{}", encoding="utf-8")

    res = verify_map_reduce_equivalence(
        exp_dir=exp_dir,
        base_dir=tmp_path,
        expected_dataset="book1",
        expected_model_tag="m",
        expected_model_digest="d",
        expected_chunk_budget=2560,
    )
    assert res["equivalent"] is False
    assert "source_sha256" in res["mismatches"]
