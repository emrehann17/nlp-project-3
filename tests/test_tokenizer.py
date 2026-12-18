"""Offline unit tests for src.tokenizer.

NOTE: Uses synthetic tiny GGUF byte-level BPE fixtures (NOT experimental results).
"""

from __future__ import annotations

import pytest

from src.tokenizer import (
    ContextBudgetError,
    GGUFBPETokenizer,
    TokenizerProvenance,
    _bytes_to_unicode,
    analyze_document_context,
    validate_context_budget,
)


def _make_synthetic_bpe_tokenizer(template: str = "") -> GGUFBPETokenizer:
    """Build a complete byte-level BPE tokenizer over all 256 byte symbols + merges."""
    b2u = _bytes_to_unicode()
    # First 256 tokens are all single-byte GPT-2 unicode symbols
    tokens = [b2u[b] for b in range(256)]
    token_types = [1] * 256

    # Add synthetic merges for "hello", " world", "Ġworld"
    extra_tokens = [
        "he",
        "ll",
        "hell",
        "hello",
        "Ġw",
        "or",
        "ld",
        "Ġwor",
        "Ġworld",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ]
    extra_types = [1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3]
    tokens.extend(extra_tokens)
    token_types.extend(extra_types)

    merges = [
        "h e",
        "l l",
        "he ll",
        "hell o",
        "Ġ w",
        "o r",
        "l d",
        "Ġw or",
        "Ġwor ld",
    ]

    prov = TokenizerProvenance(
        model_tag="synthetic:bpe",
        model_digest="synthetic-digest",
        ggml_model="gpt2",
        ggml_pre="qwen2",
        vocab_size=len(tokens),
        merges_count=len(merges),
        non_normal_token_count=4,
        add_bos_token=False,
        bos_token_id=265,
        eos_token_id=266,
        tokens_sha256="0" * 64,
        merges_sha256="1" * 64,
        token_types_sha256="2" * 64,
        reported_max_context_length=40960,
    )
    return GGUFBPETokenizer(
        tokens=tokens,
        merges=merges,
        token_types=token_types,
        provenance=prov,
        template=template,
    )


def test_bpe_encoding_is_exact_and_deterministic() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    ids1 = tok.encode("hello world")
    ids2 = tok.encode("hello world")
    assert ids1 == ids2
    # "hello" -> single merged token, " world" -> single merged token ("Ġworld")
    assert len(ids1) == 2
    assert tok.count_tokens("hello world") == 2


def test_special_token_policy_raw_vs_formatted() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    text = "<|im_start|>hello<|im_end|>"

    # Raw document mode: special tokens encoded literally (many byte tokens)
    raw_ids = tok.encode(text, allow_special_tokens=False)
    # Formatted mode: <|im_start|>, hello, <|im_end|> -> exactly 3 tokens
    fmt_ids = tok.encode(text, allow_special_tokens=True)

    assert len(fmt_ids) == 3
    assert len(raw_ids) > len(fmt_ids)


def test_chat_template_differs_for_go_think_granite_and_chatml() -> None:
    go_tok = _make_synthetic_bpe_tokenizer(template="... $.IsThinkSet ... /no_think ...")
    granite_tok = _make_synthetic_bpe_tokenizer(template="... enable_thinking ... <think></think> ...")
    chatml_tok = _make_synthetic_bpe_tokenizer(template="{% if add_generation_prompt %}")

    go_prompt = go_tok.format_chat_prompt(
        system_prompt="hello", user_prompt="hello world", think=False
    )
    granite_prompt = granite_tok.format_chat_prompt(
        system_prompt="hello", user_prompt="hello world", think=False
    )
    chatml_prompt = chatml_tok.format_chat_prompt(
        system_prompt="hello", user_prompt="hello world", think=False
    )

    assert "/no_think" in go_prompt
    assert "<think>\n\n</think>\n\n" in go_prompt
    assert granite_prompt.endswith("<|im_start|>assistant\n<think></think>")
    assert "/no_think" not in granite_prompt
    assert "/no_think" not in chatml_prompt
    assert "<think>" not in chatml_prompt


def test_validate_context_budget_passes_and_rejects_overflow() -> None:
    ok = validate_context_budget(
        formatted_prompt_tokens=3000,
        reserved_output_tokens=384,
        configured_num_ctx=4096,
        model_max_context_length=40960,
    )
    assert ok["fits"] is True
    assert ok["remaining_headroom_tokens"] == 712

    with pytest.raises(ContextBudgetError):
        validate_context_budget(
            formatted_prompt_tokens=3800,
            reserved_output_tokens=384,
            configured_num_ctx=4096,
            model_max_context_length=40960,
        )

    with pytest.raises(ContextBudgetError):
        validate_context_budget(
            formatted_prompt_tokens=100,
            reserved_output_tokens=100,
            configured_num_ctx=50000,
            model_max_context_length=40960,
        )


def test_analyze_document_context_ratios() -> None:
    res = analyze_document_context(
        document_tokens=409600,
        configured_num_ctx=4096,
        model_max_context_length=40960,
    )
    assert res["exceeds_configured_ctx"] is True
    assert res["exceeds_model_max_ctx"] is True
    assert res["ratio_to_configured_ctx"] == 100.0
    assert res["ratio_to_model_max_ctx"] == 10.0
