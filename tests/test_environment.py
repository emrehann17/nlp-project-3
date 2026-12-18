"""Offline unit tests for src.environment metadata extraction and JSON serialization.

NOTE: Uses synthetic mocked metadata responses; does not execute model inference
or require internet connectivity.
"""

from __future__ import annotations

import json
from unittest.mock import patch

from src.environment import (
    _extract_architecture,
    _extract_context_length,
    _extract_parameter_count,
    collect_environment_snapshot,
    get_ollama_info,
)


def test_model_info_extractors() -> None:
    synthetic_model_info = {
        "general.architecture": "qwen3",
        "general.parameter_count": 8190735360,
        "qwen3.context_length": 40960,
    }
    assert _extract_architecture(synthetic_model_info) == "qwen3"
    assert _extract_parameter_count(synthetic_model_info) == 8190735360
    assert _extract_context_length(synthetic_model_info) == 40960


def test_get_ollama_info_with_mocked_api() -> None:
    def fake_http(endpoint: str, path: str, payload=None, timeout: float = 10.0):
        if path == "/api/version":
            return {"version": "0.40.2"}
        if path == "/api/tags":
            return {
                "models": [
                    {
                        "name": "qwen3:8b-q4_K_M",
                        "model": "qwen3:8b-q4_K_M",
                        "digest": "abc123",
                        "size": 5200000000,
                        "modified_at": "2026-12-11T00:00:00Z",
                        "details": {
                            "family": "qwen3",
                            "parameter_size": "8.2B",
                            "quantization_level": "Q4_K_M",
                            "format": "gguf",
                        },
                    }
                ]
            }
        if path == "/api/show":
            return {
                "capabilities": ["completion", "tools", "thinking"],
                "model_info": {
                    "general.architecture": "qwen3",
                    "general.parameter_count": 8190735360,
                    "qwen3.context_length": 40960,
                },
            }
        raise AssertionError(f"Unexpected path: {path}")

    with (
        patch("src.environment._ollama_http_json", side_effect=fake_http),
        patch("src.environment._run_readonly_cmd", return_value=(0, "ollama version is 0.40.2", "")),
    ):
        info = get_ollama_info("http://localhost:11434")

    assert info["server_reachable"] is True
    assert info["server_version"] == "0.40.2"
    assert len(info["models"]) == 1
    assert info["models"][0]["reported_max_context_length"] == 40960
    assert info["models"][0]["quantization_level"] == "Q4_K_M"


def test_environment_snapshot_is_json_serializable() -> None:
    with patch(
        "src.environment.get_ollama_info",
        return_value={"endpoint": "http://localhost:11434", "server_reachable": False, "models": []},
    ):
        snapshot = collect_environment_snapshot()

    encoded = json.dumps(snapshot, indent=2)
    decoded = json.loads(encoded)
    assert decoded["schema_version"] == "1.0.0"
    assert "os" in decoded
    assert "python" in decoded
    assert "cpu" in decoded
    assert "memory" in decoded
    assert "gpu" in decoded
    assert "ollama" in decoded
