"""Offline unit tests for src.map_reduce and src.prompts (mocked Ollama client).

NOTE: All fixtures and mock responses here are SYNTHETIC TEST DATA, never
experimental results.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.map_reduce import (
    MapReduceRunConfig,
    PipelineError,
    ReductionError,
    ResumeValidationError,
    SummaryNode,
    group_nodes_for_intermediate_reduce,
    run_dry_run,
    run_map_reduce_experiment,
)
from src.ollama_client import OllamaResponseRecord
from tests.test_tokenizer import _make_synthetic_bpe_tokenizer


def _make_ok_response(content: str, model: str = "synthetic:bpe") -> OllamaResponseRecord:
    return OllamaResponseRecord(
        ok=True,
        status="completed",
        model_tag=model,
        content=content,
        thinking="",
        done=True,
        done_reason="stop",
        prompt_eval_count=100,
        prompt_eval_duration_ns=500_000_000,
        eval_count=20,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_500_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=200.0,
        eval_tokens_per_sec=20.0,
        error=None,
        warnings=(),
        raw_response={"done": True, "done_reason": "stop"},
    )


def _setup_synthetic_workspace(tmp_path: Path) -> Path:
    book1 = tmp_path / "data/documents/the_brothers_karamazov_book1.txt"
    book1.parent.mkdir(parents=True, exist_ok=True)
    book1.write_text(
        "Book I. The History Of A Family\n\n"
        "Chapter I.\nOne\n\nhello world paragraph one.\n\n"
        "Chapter II.\nTwo\n\nhello world paragraph two.\n\n"
        "Chapter III.\nThree\n\nhello world paragraph three.\n\n"
        "Chapter IV.\nFour\n\nhello world paragraph four.",
        encoding="utf-8",
    )
    ref_dir = tmp_path / "data/references"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "the_brothers_karamazov_book1_summary.txt").write_text(
        "SECRET REFERENCE SUMMARY THAT MUST NEVER APPEAR IN ANY PROMPT " * 3,
        encoding="utf-8",
    )
    return tmp_path


def test_dry_run_validates_coverage_and_complete_map_request_budget(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=4096,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=256,
        intermediate_reduce_max_tokens=512,
        final_reduce_max_tokens=1024,
    )
    report = run_dry_run(cfg=cfg, base_dir=base, tokenizer=tok)
    assert report["mode"] == "dry_run"
    assert report["chunking_statistics"]["coverage_verification"]["passed"] is True
    assert report["map_request_budget_validation"]["all_chunks_fit_num_ctx"] is True


def test_hierarchical_reduce_multi_level_provenance_and_order(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    # Tight num_ctx forces at least one intermediate Reduce level before Final Reduce
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1700,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=150,
        intermediate_reduce_max_tokens=150,
        final_reduce_max_tokens=600,
    )

    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []
    call_idx = {"n": 0}

    def fake_chat(**kwargs):
        call_idx["n"] += 1
        # Verify reference summary never leaks into prompt
        assert "SECRET REFERENCE SUMMARY" not in kwargs["user_prompt"]
        assert "SECRET REFERENCE SUMMARY" not in (kwargs.get("system_prompt") or "")
        # Map outputs slightly longer so 4 Map summaries exceed Final Reduce prompt budget
        if call_idx["n"] <= 4:
            return _make_ok_response(("hello world summary " * 15).strip())
        return _make_ok_response("hello world concise synthesis.")

    mock_client.chat.side_effect = fake_chat

    res = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=base,
        output_root=base / "experiments",
        tokenizer=tok,
        client=mock_client,
        verbose=False,
    )
    assert res["status"] == "completed"
    final_data = json.loads((Path(res["experiment_dir"]) / "final_result.json").read_text())
    assert final_data["all_source_chunks_represented"] is True
    assert final_data["intermediate_reduce_levels"] >= 1
    assert final_data["contributing_source_chunk_ids"] == [
        "chunk_0001",
        "chunk_0002",
        "chunk_0003",
        "chunk_0004",
    ]


def test_truncated_map_response_fails_experiment_and_preserves_failure(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=4096,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=256,
        intermediate_reduce_max_tokens=512,
        final_reduce_max_tokens=1024,
    )

    truncated = OllamaResponseRecord(
        ok=True,
        status="truncated_by_num_predict",
        model_tag="synthetic:bpe",
        content="Cut off mid sentence",
        thinking="",
        done=True,
        done_reason="length",
        prompt_eval_count=100,
        prompt_eval_duration_ns=100_000_000,
        eval_count=256,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_100_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=1000.0,
        eval_tokens_per_sec=256.0,
        error=None,
        warnings=("Generation stopped due to num_predict limit (done_reason='length').",),
        raw_response={"done": True, "done_reason": "length"},
    )

    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []
    mock_client.chat.side_effect = [_make_ok_response("Chunk 1 ok."), truncated]

    with pytest.raises(PipelineError, match="incomplete"):
        run_map_reduce_experiment(
            cfg=cfg,
            base_dir=base,
            output_root=base / "experiments",
            tokenizer=tok,
            client=mock_client,
            verbose=False,
        )

    exp_dirs = list((base / "experiments").iterdir())
    assert len(exp_dirs) == 1
    manifest = json.loads((exp_dirs[0] / "experiment_manifest.json").read_text())
    assert manifest["status"] == "failed"
    map_data = json.loads((exp_dirs[0] / "map_results.json").read_text())
    assert len(map_data["completed"]) == 1
    assert len(map_data["failed_attempts"]) == 1


def test_checkpoint_resume_succeeds_when_matching_and_rejects_mismatch(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=4096,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=256,
        intermediate_reduce_max_tokens=512,
        final_reduce_max_tokens=1024,
    )

    # First run fails on chunk 2 after checkpointing chunk 1
    failed_resp = OllamaResponseRecord(
        ok=False,
        status="http_error",
        model_tag="synthetic:bpe",
        content="",
        thinking="",
        done=False,
        done_reason=None,
        prompt_eval_count=None,
        prompt_eval_duration_ns=None,
        eval_count=None,
        eval_duration_ns=None,
        load_duration_ns=None,
        total_duration_ns=None,
        cached_tokens=None,
        prompt_tokens_per_sec=None,
        eval_tokens_per_sec=None,
        error="HTTP 500",
        warnings=(),
        raw_response=None,
    )
    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []
    mock_client.chat.side_effect = [_make_ok_response("Chunk 1 ok."), failed_resp]

    with pytest.raises(PipelineError):
        run_map_reduce_experiment(
            cfg=cfg,
            base_dir=base,
            output_root=base / "experiments",
            tokenizer=tok,
            client=mock_client,
            verbose=False,
        )

    exp_dir = next((base / "experiments").iterdir())

    # Attempting to resume with a different seed must fail loudly
    bad_cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=4096,
        seed=999,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=256,
        intermediate_reduce_max_tokens=512,
        final_reduce_max_tokens=1024,
    )
    with pytest.raises(ResumeValidationError):
        run_map_reduce_experiment(
            cfg=bad_cfg,
            base_dir=base,
            output_root=base / "experiments",
            tokenizer=tok,
            client=mock_client,
            resume_dir=exp_dir,
            verbose=False,
        )

    # Resuming with identical config reuses chunk 1 and finishes remaining 3 chunks + final reduce (4 calls)
    resume_client = MagicMock()
    resume_client.get_running_models.return_value = []
    resume_client.chat.return_value = _make_ok_response("Resumed summary.")

    res = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=base,
        output_root=base / "experiments",
        tokenizer=tok,
        client=resume_client,
        resume_dir=exp_dir,
        verbose=False,
    )
    assert res["status"] == "completed"
    # 3 remaining Map chunks + 1 Final Reduce = 4 calls (chunk 1 reused!)
    assert resume_client.chat.call_count == 4


def test_group_nodes_rejects_oversized_single_summary() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1000,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=100,
        intermediate_reduce_max_tokens=300,
        final_reduce_max_tokens=300,
    )
    huge_node = SummaryNode(
        node_id="map_0001",
        level=0,
        text="x" * 2000,
        token_count=2000,
        source_chunk_ids=("chunk_0001",),
        parent_node_ids=("chunk_0001",),
    )
    with pytest.raises(ReductionError, match="Oversized"):
        group_nodes_for_intermediate_reduce(
            [huge_node], level=1, tokenizer=tok, cfg=cfg
        )


def test_balanced_grouping_eliminates_tail_skew_and_preserves_order() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    # 6 equal-size summaries where greedy packs [5, 1] and balanced packs [3, 3]
    text = ("hello world " * 40).strip()
    tok_cnt = tok.count_tokens(text, allow_special_tokens=False)
    nodes = [
        SummaryNode(
            node_id=f"map_{i + 1:04d}",
            level=0,
            text=text,
            token_count=tok_cnt,
            source_chunk_ids=(f"chunk_{i + 1:04d}",),
            parent_node_ids=(f"chunk_{i + 1:04d}",),
        )
        for i in range(6)
    ]

    # Pick num_ctx so greedy packs unevenly ([5, 1] or [4, 2]) and balanced packs [3, 3]
    greedy_cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1850,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=100,
        intermediate_reduce_max_tokens=200,
        final_reduce_max_tokens=300,
        reduce_grouping_strategy="greedy",
    )
    balanced_cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1850,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=100,
        intermediate_reduce_max_tokens=200,
        final_reduce_max_tokens=300,
        reduce_grouping_strategy="balanced",
    )

    g_groups = group_nodes_for_intermediate_reduce(nodes, level=1, tokenizer=tok, cfg=greedy_cfg)
    b_groups = group_nodes_for_intermediate_reduce(nodes, level=1, tokenizer=tok, cfg=balanced_cfg)

    g_sizes = [len(g) for g in g_groups]
    b_sizes = [len(g) for g in b_groups]

    # Verify exact order and complete node preservation in both strategies
    assert [n.node_id for g in g_groups for n in g] == [n.node_id for n in nodes]
    assert [n.node_id for g in b_groups for n in g] == [n.node_id for n in nodes]
    assert len(g_groups) == len(b_groups) == 2
    assert max(b_sizes) - min(b_sizes) < max(g_sizes) - min(g_sizes)
    assert b_sizes == [3, 3]


def test_balanced_grouping_uses_original_source_token_weight_not_summary_length() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    text = ("hello world " * 40).strip()
    tok_cnt = tok.count_tokens(text, allow_special_tokens=False)
    # All 6 summaries have identical summary length, but first 2 represent 2500 source tokens each (5000 total)
    # and last 4 represent 1250 source tokens each (5000 total).
    # Balancing by source_token_weight MUST split [2, 4] (5000 vs 5000), NOT [3, 3] (6250 vs 3750)!
    weights = [2500, 2500, 1250, 1250, 1250, 1250]
    nodes = [
        SummaryNode(
            node_id=f"map_{i + 1:04d}",
            level=0,
            text=text,
            token_count=tok_cnt,
            source_chunk_ids=(f"chunk_{i + 1:04d}",),
            parent_node_ids=(f"chunk_{i + 1:04d}",),
            source_token_weight=weights[i],
        )
        for i in range(6)
    ]

    balanced_cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1850,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=100,
        intermediate_reduce_max_tokens=200,
        final_reduce_max_tokens=300,
        reduce_grouping_strategy="balanced",
    )
    b_groups = group_nodes_for_intermediate_reduce(nodes, level=1, tokenizer=tok, cfg=balanced_cfg)
    assert [len(g) for g in b_groups] == [2, 4]
    assert [sum(n.effective_source_weight() for n in g) for g in b_groups] == [5000, 5000]


def test_mid_level_reduce_checkpoint_resumes_from_next_group(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1700,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=150,
        intermediate_reduce_max_tokens=150,
        final_reduce_max_tokens=600,
        reduce_grouping_strategy="balanced",
    )

    failed_resp = OllamaResponseRecord(
        ok=False,
        status="http_error",
        model_tag="synthetic:bpe",
        content="",
        thinking="",
        done=False,
        done_reason=None,
        prompt_eval_count=None,
        prompt_eval_duration_ns=None,
        eval_count=None,
        eval_duration_ns=None,
        load_duration_ns=None,
        total_duration_ns=None,
        cached_tokens=None,
        prompt_tokens_per_sec=None,
        eval_tokens_per_sec=None,
        error="HTTP 500",
        warnings=(),
        raw_response=None,
    )

    # 4 Map ok -> Reduce L1 Group 1 ok -> Reduce L1 Group 2 fails!
    first_client = MagicMock()
    first_client.get_running_models.return_value = []
    long_map = ("hello world summary " * 15).strip()
    first_client.chat.side_effect = [
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response("L1 group 1 ok."),
        failed_resp,
    ]
    with pytest.raises(ReductionError):
        run_map_reduce_experiment(
            cfg=cfg,
            base_dir=base,
            output_root=base / "experiments",
            tokenizer=tok,
            client=first_client,
            verbose=False,
        )

    exp_dir = next((base / "experiments").iterdir())
    resume_client = MagicMock()
    resume_client.get_running_models.return_value = []
    resume_client.chat.return_value = _make_ok_response("Resumed reduce output.")

    res = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=base,
        output_root=base / "experiments",
        tokenizer=tok,
        client=resume_client,
        resume_dir=exp_dir,
        verbose=False,
    )
    assert res["status"] == "completed"
    # Verify L1 Group 1 was reused from checkpoint (never regenerated on resume)
    reduce_saved = json.loads((exp_dir / "reduce_results.json").read_text(encoding="utf-8"))
    l1_groups = reduce_saved["levels"][0]["groups"]
    assert l1_groups[0]["response"]["content"] == "L1 group 1 ok."
    # All 4 Map chunks + L1 Group 1 (5 requests) were reused from checkpoint
    assert resume_client.chat.call_count == res["totals"]["total_llm_requests"] - 5


def test_adaptive_map_retry_succeeds_at_384_and_preserves_truncated_attempt(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=4096,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=256,
        map_retry_max_tokens=384,
        intermediate_reduce_max_tokens=512,
        final_reduce_max_tokens=1024,
    )
    truncated = OllamaResponseRecord(
        ok=True,
        status="truncated_by_num_predict",
        model_tag="synthetic:bpe",
        content="Cut off at 256",
        thinking="",
        done=True,
        done_reason="length",
        prompt_eval_count=100,
        prompt_eval_duration_ns=100_000_000,
        eval_count=256,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_100_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=1000.0,
        eval_tokens_per_sec=256.0,
        error=None,
        warnings=("Generation stopped due to num_predict limit (done_reason='length').",),
        raw_response={"done": True, "done_reason": "length"},
    )
    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []
    # Chunk 1 ok, Chunk 2 truncates at 256 -> retries at 384 and succeeds, Chunks 3 & 4 ok, Final ok
    mock_client.chat.side_effect = [
        _make_ok_response("Chunk 1 ok."),
        truncated,
        _make_ok_response("Chunk 2 completed at 384."),
        _make_ok_response("Chunk 3 ok."),
        _make_ok_response("Chunk 4 ok."),
        _make_ok_response("Final ok."),
    ]
    res = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=base,
        output_root=base / "experiments",
        tokenizer=tok,
        client=mock_client,
        verbose=False,
    )
    assert res["status"] == "completed"
    # Verify retry call used num_predict=384
    retry_call_opts = mock_client.chat.call_args_list[2].kwargs["options"]
    assert retry_call_opts.num_predict == 384

    map_saved = json.loads((Path(res["experiment_dir"]) / "map_results.json").read_text(encoding="utf-8"))
    assert len(map_saved["failed_attempts"]) == 1
    assert map_saved["failed_attempts"][0]["retry_triggered"] is True
    assert map_saved["completed"][1]["used_adaptive_budget_retry"] is True
    assert map_saved["completed"][1]["effective_num_predict"] == 384


def test_adaptive_map_retry_halts_if_384_also_truncates(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=4096,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=256,
        map_retry_max_tokens=384,
        intermediate_reduce_max_tokens=512,
        final_reduce_max_tokens=1024,
    )
    truncated = OllamaResponseRecord(
        ok=True,
        status="truncated_by_num_predict",
        model_tag="synthetic:bpe",
        content="Still cut off",
        thinking="",
        done=True,
        done_reason="length",
        prompt_eval_count=100,
        prompt_eval_duration_ns=100_000_000,
        eval_count=384,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_100_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=1000.0,
        eval_tokens_per_sec=256.0,
        error=None,
        warnings=("Generation stopped due to num_predict limit (done_reason='length').",),
        raw_response={"done": True, "done_reason": "length"},
    )
    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []
    mock_client.chat.side_effect = [truncated, truncated]

    with pytest.raises(PipelineError, match="incomplete"):
        run_map_reduce_experiment(
            cfg=cfg,
            base_dir=base,
            output_root=base / "experiments",
            tokenizer=tok,
            client=mock_client,
            verbose=False,
        )
    exp_dir = next((base / "experiments").iterdir())
    map_saved = json.loads((exp_dir / "map_results.json").read_text(encoding="utf-8"))
    # Both the 256 attempt and the 384 retry attempt are recorded in failed_attempts
    assert len(map_saved["failed_attempts"]) == 2


def test_adaptive_intermediate_reduce_retry_succeeds_and_logs_truncation(tmp_path: Path) -> None:
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1700,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=150,
        intermediate_reduce_max_tokens=150,
        intermediate_reduce_retry_max_tokens=220,
        final_reduce_max_tokens=600,
        reduce_grouping_strategy="balanced",
    )
    truncated_reduce = OllamaResponseRecord(
        ok=True,
        status="truncated_by_num_predict",
        model_tag="synthetic:bpe",
        content="Cut off reduce",
        thinking="",
        done=True,
        done_reason="length",
        prompt_eval_count=100,
        prompt_eval_duration_ns=100_000_000,
        eval_count=150,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_100_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=1000.0,
        eval_tokens_per_sec=150.0,
        error=None,
        warnings=("Generation stopped due to num_predict limit (done_reason='length').",),
        raw_response={"done": True, "done_reason": "length"},
    )
    long_map = ("hello world summary " * 15).strip()
    mock_client = MagicMock()
    mock_client.get_running_models.return_value = []
    # 4 Map ok -> L1 Group 1 truncates at 150 -> retries at <=220 and succeeds -> rest succeed
    mock_client.chat.side_effect = [
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        truncated_reduce,
        _make_ok_response("L1 group 1 retried ok."),
        _make_ok_response("L1 group 2 ok."),
        _make_ok_response("L2 or final ok."),
        _make_ok_response("Final ok."),
    ]
    res = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=base,
        output_root=base / "experiments",
        tokenizer=tok,
        client=mock_client,
        verbose=False,
    )
    assert res["status"] == "completed"
    red_saved = json.loads((Path(res["experiment_dir"]) / "reduce_results.json").read_text(encoding="utf-8"))
    assert len(red_saved["failed_attempts"]) == 1
    assert red_saved["failed_attempts"][0]["retry_triggered"] is True
    assert red_saved["levels"][0]["groups"][0]["used_adaptive_budget_retry"] is True


def test_resume_deduplicates_failed_attempts_and_preserves_manifest_history(tmp_path: Path) -> None:
    """Regression test for Phase 6 ANOM-001 (duplicate failed_attempts) & ANOM-002 (manifest created_at/migrations)."""
    base = _setup_synthetic_workspace(tmp_path)
    tok = _make_synthetic_bpe_tokenizer()
    cfg = MapReduceRunConfig(
        dataset_name="book1",
        model_tag="synthetic:bpe",
        num_ctx=1700,
        chunk_token_budget=120,
        overlap_tokens=0,
        map_max_tokens=150,
        map_retry_max_tokens=220,
        intermediate_reduce_max_tokens=150,
        intermediate_reduce_retry_max_tokens=220,
        final_reduce_max_tokens=600,
        reduce_grouping_strategy="balanced",
    )
    truncated_map = OllamaResponseRecord(
        ok=True,
        status="truncated_by_num_predict",
        model_tag="synthetic:bpe",
        content="Cut off map",
        thinking="",
        done=True,
        done_reason="length",
        prompt_eval_count=100,
        prompt_eval_duration_ns=100_000_000,
        eval_count=150,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_100_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=1000.0,
        eval_tokens_per_sec=150.0,
        error=None,
        warnings=("truncated",),
        raw_response={"done": True, "done_reason": "length"},
    )
    truncated_reduce = OllamaResponseRecord(
        ok=True,
        status="truncated_by_num_predict",
        model_tag="synthetic:bpe",
        content="Cut off reduce",
        thinking="",
        done=True,
        done_reason="length",
        prompt_eval_count=100,
        prompt_eval_duration_ns=100_000_000,
        eval_count=150,
        eval_duration_ns=1_000_000_000,
        load_duration_ns=0,
        total_duration_ns=1_100_000_000,
        cached_tokens=None,
        prompt_tokens_per_sec=1000.0,
        eval_tokens_per_sec=150.0,
        error=None,
        warnings=("truncated",),
        raw_response={"done": True, "done_reason": "length"},
    )
    long_map = ("hello world summary " * 15).strip()

    # Run 1: Map chunk 1 retries (1 failed attempt), all 4 Map complete, L1 group 1 ok,
    # L1 group 2 truncates twice -> halts with reduce_results.json containing map + reduce failed_attempts.
    mock_client_1 = MagicMock()
    mock_client_1.get_running_models.return_value = []
    mock_client_1.chat.side_effect = [
        truncated_map,
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response(long_map),
        _make_ok_response("L1 group 1 ok."),
        truncated_reduce,
        truncated_reduce,
    ]
    with pytest.raises(ReductionError):
        run_map_reduce_experiment(
            cfg=cfg,
            base_dir=base,
            output_root=base / "experiments",
            tokenizer=tok,
            client=mock_client_1,
            verbose=False,
        )

    exp_dir = next((base / "experiments").iterdir())
    manifest_path = exp_dir / "experiment_manifest.json"
    orig_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    orig_created_at = orig_manifest["created_at_utc"]
    # Simulate an explicit manifest migration record prior to resume
    orig_manifest["manifest_migrations"] = [{"decision": "D-019", "note": "synthetic migration"}]
    manifest_path.write_text(json.dumps(orig_manifest, indent=2) + "\n", encoding="utf-8")

    # Run 2: Resume and complete cleanly (remaining L1 groups + Final)
    mock_client_2 = MagicMock()
    mock_client_2.get_running_models.return_value = []
    mock_client_2.chat.side_effect = [
        _make_ok_response("L1 group 2 ok on resume."),
        _make_ok_response("L1 group 3 ok on resume."),
        _make_ok_response("Final ok on resume."),
    ]
    res = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=base,
        output_root=base / "experiments",
        tokenizer=tok,
        client=mock_client_2,
        resume_dir=exp_dir,
        verbose=False,
    )
    assert res["status"] == "completed"

    # Verify ANOM-002 fix: created_at_utc and manifest_migrations preserved, resume_history appended
    final_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert final_manifest["created_at_utc"] == orig_created_at
    assert len(final_manifest["resume_history"]) == 1
    assert final_manifest["manifest_migrations"] == [{"decision": "D-019", "note": "synthetic migration"}]

    # Verify ANOM-001 fix: map chunk_0001 failed attempt is NOT duplicated in reduce_results.json
    red_saved = json.loads((exp_dir / "reduce_results.json").read_text(encoding="utf-8"))
    map_failed_in_reduce = [fa for fa in red_saved["failed_attempts"] if fa.get("stage") == "map"]
    assert len(map_failed_in_reduce) == 1
    # Total unique failed attempts = 1 (map chunk_0001) + 2 (L1 group 2 initial & retry) = 3
    assert len(red_saved["failed_attempts"]) == 3
