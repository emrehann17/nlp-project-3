"""Offline unit tests for src.benchmark (synthetic fixtures, no model inference)."""

from __future__ import annotations

from src.benchmark import (
    compute_aggregate_metrics,
    generate_anonymized_review_markdown,
    select_paragraph_excerpt,
)
from tests.test_tokenizer import _make_synthetic_bpe_tokenizer


def test_select_paragraph_excerpt_is_deterministic_and_preserves_paragraphs() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    synthetic_book = (
        "Chapter I.\nTitle\n\n"
        "hello world hello world.\n\n"
        "hello world hello world hello world.\n\n"
        "hello world final paragraph."
    )
    ex1 = select_paragraph_excerpt(
        synthetic_book,
        excerpt_id="syn_1",
        start_anchor="Chapter I.",
        target_tokens=20,
        primary_tokenizer=tok,
        all_tokenizers={"m1": tok},
    )
    ex2 = select_paragraph_excerpt(
        synthetic_book,
        excerpt_id="syn_1",
        start_anchor="Chapter I.",
        target_tokens=20,
        primary_tokenizer=tok,
        all_tokenizers={"m1": tok},
    )
    assert ex1 == ex2
    assert ex1.text.startswith("Chapter I.")
    assert synthetic_book[ex1.start_char : ex1.end_char] == ex1.text
    assert ex1.paragraph_count >= 1


def test_compute_aggregate_metrics_handles_mixed_success_and_failure() -> None:
    synthetic_records = [
        {
            "response": {
                "ok": True,
                "prompt_tokens_per_sec": 100.0,
                "eval_tokens_per_sec": 10.0,
                "total_duration_ns": 5_000_000_000,
                "eval_count": 50,
                "content": "one two three four",
            }
        },
        {
            "response": {
                "ok": True,
                "prompt_tokens_per_sec": 200.0,
                "eval_tokens_per_sec": 20.0,
                "total_duration_ns": 3_000_000_000,
                "eval_count": 70,
                "content": "one two three four five six",
            }
        },
        {
            "response": {
                "ok": False,
                "prompt_tokens_per_sec": None,
                "eval_tokens_per_sec": None,
                "total_duration_ns": None,
                "eval_count": None,
                "content": "",
            }
        },
    ]
    agg = compute_aggregate_metrics(synthetic_records)
    assert agg["total_measured_requests"] == 3
    assert agg["successful_requests"] == 2
    assert agg["failed_requests"] == 1
    assert agg["prompt_tokens_per_sec"]["mean"] == 150.0
    assert agg["eval_tokens_per_sec"]["mean"] == 15.0
    assert agg["total_duration_seconds"]["mean"] == 4.0
    assert agg["summary_word_count"]["mean"] == 5.0


def test_anonymized_review_hides_model_names_and_leaves_scores_unfilled() -> None:
    excerpts = [
        {
            "excerpt_id": "excerpt_512",
            "target_tokens": 512,
            "start_line": 1,
            "end_line": 10,
            "start_char": 0,
            "end_char": 100,
            "paragraph_count": 2,
            "whitespace_word_count": 20,
            "sha256": "abc",
            "text": "Synthetic excerpt text.",
        }
    ]
    runs = [
        {
            "excerpt_id": "excerpt_512",
            "model_tag": "qwen3:8b-q4_K_M",
            "repetition": 1,
            "response": {"status": "completed", "content": "Summary from 8B.", "eval_count": 10},
        },
        {
            "excerpt_id": "excerpt_512",
            "model_tag": "qwen3:4b-instruct-2507-q4_K_M",
            "repetition": 1,
            "response": {"status": "completed", "content": "Summary from 4B.", "eval_count": 10},
        },
        {
            "excerpt_id": "excerpt_512",
            "model_tag": "granite4.2:8b-q4_K_M",
            "repetition": 1,
            "response": {"status": "completed", "content": "Summary from Granite.", "eval_count": 10},
        },
    ]
    md, key = generate_anonymized_review_markdown(
        excerpts=excerpts,
        measured_runs=runs,
        model_order=("qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b-q4_K_M", "granite4.2:8b-q4_K_M"),
    )
    assert "qwen3:8b-q4_K_M" not in md
    assert "qwen3:4b-instruct-2507-q4_K_M" not in md
    assert "granite4.2:8b-q4_K_M" not in md
    assert "Model Alpha" in md
    assert "Model Beta" in md
    assert "Model Gamma" in md
    assert "| Factual accuracy |  |  |  | |" in md
    assert key["blinding_map"]["Model Gamma"] == "granite4.2:8b-q4_K_M"
