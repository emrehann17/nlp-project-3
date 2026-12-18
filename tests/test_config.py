"""Offline unit tests for src.config (synthetic test data, not experimental results)."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.config import (
    ConfigValidationError,
    DatasetRegistry,
    EvaluationReferencePaths,
    ExperimentConfig,
    GenerationInputPaths,
    PROVISIONAL_NUM_CTX,
    PROVISIONAL_SEED,
    PROVISIONAL_TEMPERATURE,
)


def test_default_provisional_config_is_valid() -> None:
    cfg = ExperimentConfig()
    assert cfg.num_ctx == PROVISIONAL_NUM_CTX == 4096
    assert cfg.temperature == PROVISIONAL_TEMPERATURE == 0.1
    assert cfg.seed == PROVISIONAL_SEED == 42
    assert cfg.settings_status == "provisional_development_defaults"


def test_generation_inputs_and_evaluation_references_are_separated() -> None:
    cfg_book1 = ExperimentConfig(dataset_name="book1")
    gen_path = cfg_book1.get_generation_input_path()
    ref_path = cfg_book1.get_evaluation_reference_path()

    assert "documents" in gen_path.parts
    assert "references" not in gen_path.parts
    assert "references" in ref_path.parts
    assert gen_path != ref_path

    cfg_full = ExperimentConfig(dataset_name="full_book")
    assert cfg_full.get_generation_input_path() == cfg_full.datasets.generation_inputs.clean_full_book
    assert (
        cfg_full.get_evaluation_reference_path()
        == cfg_full.datasets.evaluation_references.full_book_summary
    )


@pytest.mark.parametrize(
    "bad_endpoint",
    [
        "",
        "ftp://localhost:11434",
        "https://api.openai.com/v1",
        "http://192.168.1.50:11434",
        "http://example.com:11434",
    ],
)
def test_remote_or_invalid_ollama_endpoint_rejected(bad_endpoint: str) -> None:
    with pytest.raises(ConfigValidationError):
        ExperimentConfig(ollama_endpoint=bad_endpoint)


@pytest.mark.parametrize(
    "local_endpoint",
    [
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
    ],
)
def test_local_ollama_endpoints_accepted(local_endpoint: str) -> None:
    cfg = ExperimentConfig(ollama_endpoint=local_endpoint)
    assert cfg.ollama_endpoint == local_endpoint


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model_tag": ""},
        {"model_tag": "qwen3 8b"},
        {"num_ctx": 64},
        {"num_ctx": -1},
        {"temperature": -0.1},
        {"temperature": 2.5},
        {"seed": -1},
        {"think": "false"},
        {"max_tokens": 0},
        {"max_tokens": 4096},
        {"chunk_token_budget": 0},
        {"chunk_overlap": -1},
        {"chunk_overlap": 2560},
        {"chunk_token_budget": 3900, "map_max_tokens": 300},
        {"dataset_name": "unknown_dataset"},
    ],
)
def test_invalid_numeric_or_categorical_settings_rejected(kwargs: dict) -> None:
    with pytest.raises(ConfigValidationError):
        ExperimentConfig(**kwargs)


def test_config_json_serialization_roundtrip() -> None:
    cfg = ExperimentConfig(
        model_tag="qwen3:4b-instruct-2507-q4_K_M",
        dataset_name="full_book",
        experiment_output_dir=Path("experiments/pilot"),
    )
    serialized = cfg.to_json()
    parsed = json.loads(serialized)

    assert parsed["model_tag"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert parsed["num_ctx"] == 4096
    assert parsed["temperature"] == 0.1
    assert parsed["seed"] == 42
    assert parsed["dataset_name"] == "full_book"
    assert parsed["experiment_output_dir"] == "experiments/pilot"
    assert "generation_inputs" in parsed["datasets"]
    assert "evaluation_references" in parsed["datasets"]


def test_dataset_registry_resolve_relative_to(tmp_path: Path) -> None:
    reg = DatasetRegistry(
        generation_inputs=GenerationInputPaths(),
        evaluation_references=EvaluationReferencePaths(),
    ).resolve_relative_to(tmp_path)
    assert reg.generation_inputs.raw_full_book == tmp_path / "data/raw/the_brothers_karamazov_full_book.txt"
    assert reg.evaluation_references.pilot_book1_summary == tmp_path / "data/references/the_brothers_karamazov_book1_summary.txt"
