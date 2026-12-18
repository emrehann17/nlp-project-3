"""Offline unit tests for src.baseline (synthetic fixtures, no model inference)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.baseline import run_truncated_baseline, select_truncated_prefix
from src.config import ConfigValidationError
from src.ollama_client import OllamaResponseRecord
from tests.test_tokenizer import _make_synthetic_bpe_tokenizer


def test_select_truncated_prefix_is_deterministic_and_prefers_sentence_boundary() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    sentences = [f"hello world sentence number {i}." for i in range(1, 35)]
    doc = " ".join(sentences)

    sel1 = select_truncated_prefix(doc, tokenizer=tok, num_ctx=1500, final_max_tokens=200, think=False)
    sel2 = select_truncated_prefix(doc, tokenizer=tok, num_ctx=1500, final_max_tokens=200, think=False)

    assert sel1 == sel2
    assert sel1.intentional_truncation is True
    assert sel1.start_char == 0
    assert doc.startswith(sel1.prefix_text)
    assert sel1.ended_on_sentence_boundary is True
    assert sel1.prefix_text.endswith(".")
    assert sel1.formatted_prompt_tokens + sel1.reserved_output_tokens <= 1500
    assert sel1.supplied_prefix_tokens + sel1.omitted_source_tokens == sel1.total_source_tokens
    assert 0.0 < sel1.token_coverage_percent < 100.0


def test_select_truncated_prefix_rejects_empty_and_impossible_budget() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    with pytest.raises(ConfigValidationError):
        select_truncated_prefix("   ", tokenizer=tok, num_ctx=1000, final_max_tokens=100)
    with pytest.raises(ConfigValidationError):
        select_truncated_prefix("hello world.", tokenizer=tok, num_ctx=1000, final_max_tokens=1000)


def test_run_truncated_baseline_persists_result_and_isolates_references(tmp_path: Path) -> None:
    book1 = tmp_path / "data/documents/the_brothers_karamazov_book1.txt"
    book1.parent.mkdir(parents=True, exist_ok=True)
    book1.write_text(" ".join(f"hello world sentence {i}." for i in range(1, 30)), encoding="utf-8")

    ref = tmp_path / "data/references/the_brothers_karamazov_book1_summary.txt"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text("SECRET SPARKNOTES REFERENCE TEXT THAT MUST NOT LEAK " * 3, encoding="utf-8")

    tok = _make_synthetic_bpe_tokenizer()
    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []

    def fake_chat(**kwargs):
        assert "SECRET SPARKNOTES REFERENCE" not in kwargs["user_prompt"]
        assert "SECRET SPARKNOTES REFERENCE" not in (kwargs.get("system_prompt") or "")
        return OllamaResponseRecord(
            ok=True,
            status="completed",
            model_tag="synthetic:bpe",
            content="Synthetic baseline summary.",
            thinking="",
            done=True,
            done_reason="stop",
            prompt_eval_count=300,
            prompt_eval_duration_ns=500_000_000,
            eval_count=10,
            eval_duration_ns=500_000_000,
            load_duration_ns=0,
            total_duration_ns=1_000_000_000,
            cached_tokens=None,
            prompt_tokens_per_sec=600.0,
            eval_tokens_per_sec=20.0,
            error=None,
            warnings=(),
            raw_response={"done": True, "done_reason": "stop"},
        )

    mock_client.chat.side_effect = fake_chat

    res = run_truncated_baseline(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1200,
        final_max_tokens=200,
        base_dir=tmp_path,
        output_root=tmp_path / "experiments",
        tokenizer=tok,
        client=mock_client,
    )
    assert res["status"] == "completed"
    saved = json.loads(Path(res["result_path"]).read_text(encoding="utf-8"))
    assert saved["truncation"]["intentional_truncation"] is True
    assert "NOT attention-related Lost in the Middle" in saved["methodological_note"]
