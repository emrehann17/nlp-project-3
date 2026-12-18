"""Offline unit tests for src.ollama_client (mocked responses, no network)."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from src.config import ConfigValidationError
from src.ollama_client import (
    GenerationOptions,
    LocalOllamaClient,
    ReferenceLeakageError,
    ensure_not_reference_path,
    parse_chat_response,
)


def test_local_endpoint_only_enforced() -> None:
    client = LocalOllamaClient("http://127.0.0.1:11434")
    assert client.endpoint == "http://127.0.0.1:11434"

    with pytest.raises(ConfigValidationError):
        LocalOllamaClient("https://api.openai.com")


def test_build_chat_payload_is_stateless_with_explicit_think_false() -> None:
    client = LocalOllamaClient()
    opts = GenerationOptions(num_ctx=4096, temperature=0.1, seed=42, num_predict=384, think=False)
    payload = client.build_chat_payload(
        model_tag="qwen3:8b-q4_K_M",
        system_prompt="System instruction.",
        user_prompt="Summarize this excerpt.",
        options=opts,
    )
    assert payload["stream"] is False
    assert payload["think"] is False
    assert len(payload["messages"]) == 2
    assert payload["options"] == {
        "num_ctx": 4096,
        "temperature": 0.1,
        "seed": 42,
        "num_predict": 384,
    }


def test_reference_path_and_reference_text_leakage_blocked() -> None:
    with pytest.raises(ReferenceLeakageError):
        ensure_not_reference_path(Path("data/references/the_brothers_karamazov_summary.txt"))

    forbidden = "This is a synthetic reference summary snippet exceeding forty characters."
    client = LocalOllamaClient(forbidden_reference_substrings=(forbidden,))
    opts = GenerationOptions(num_ctx=4096, temperature=0.1, seed=42, num_predict=128, think=False)
    with pytest.raises(ReferenceLeakageError):
        client.build_chat_payload(
            model_tag="qwen3:8b-q4_K_M",
            user_prompt=f"Use this: {forbidden}",
            options=opts,
        )


def test_parse_chat_response_completed_and_rates() -> None:
    raw = {
        "model": "qwen3:8b-q4_K_M",
        "message": {"role": "assistant", "content": "A clear summary."},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 500,
        "prompt_eval_duration": 2_000_000_000,
        "eval_count": 100,
        "eval_duration": 5_000_000_000,
        "load_duration": 100_000_000,
        "total_duration": 7_100_000_000,
    }
    rec = parse_chat_response(raw, requested_model="qwen3:8b-q4_K_M", think_expected=False)
    assert rec.ok is True
    assert rec.status == "completed"
    assert rec.prompt_tokens_per_sec == 250.0
    assert rec.eval_tokens_per_sec == 20.0
    assert rec.warnings == ()


def test_parse_chat_response_handles_empty_incomplete_and_unexpected_thinking() -> None:
    empty = parse_chat_response(
        {"model": "m", "message": {"role": "assistant", "content": "   "}, "done": True},
        requested_model="m",
        think_expected=False,
    )
    assert empty.ok is False
    assert empty.status == "empty_response"

    incomplete = parse_chat_response(
        {"model": "m", "message": {"role": "assistant", "content": "Partial"}, "done": False},
        requested_model="m",
        think_expected=False,
    )
    assert incomplete.ok is False
    assert incomplete.status == "incomplete_generation"

    leaky_think = parse_chat_response(
        {
            "model": "m",
            "message": {"role": "assistant", "content": "Answer", "thinking": "secret chain"},
            "done": True,
            "done_reason": "stop",
        },
        requested_model="m",
        think_expected=False,
    )
    assert leaky_think.ok is True
    assert leaky_think.status == "completed_with_warnings"
    assert len(leaky_think.warnings) == 1


def test_chat_handles_http_error_and_malformed_json_without_retrying() -> None:
    client = LocalOllamaClient()
    opts = GenerationOptions(num_ctx=4096, temperature=0.1, seed=42, num_predict=128, think=False)

    http_err = HTTPError(
        url="http://localhost:11434/api/chat",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=BytesIO(b"model crashed"),
    )
    with patch("src.ollama_client.urlopen", side_effect=http_err) as mock_open:
        rec = client.chat(model_tag="m", user_prompt="hi", options=opts)
        assert mock_open.call_count == 1
        assert rec.ok is False
        assert rec.status == "http_error"
        assert "500" in (rec.error or "")

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{not valid json"

    with patch("src.ollama_client.urlopen", return_value=FakeResp()):
        rec2 = client.chat(model_tag="m", user_prompt="hi", options=opts)
        assert rec2.ok is False
        assert rec2.status == "malformed_json"
