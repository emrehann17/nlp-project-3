"""Centralized configuration and dataset path registry for NLP Project III.

All default model and generation settings defined here are provisional
development defaults only. They have not been experimentally optimized and
must not be treated as final research parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


class ConfigValidationError(ValueError):
    """Raised when an experiment or dataset configuration is invalid."""


# Selected model (Phase 3 human researcher decision; see DECISION_LOG.md)
SELECTED_MODEL_TAG = "qwen3:4b-instruct-2507-q4_K_M"

# Provisional development defaults (NOT experimentally optimized or final)
PROVISIONAL_DEFAULT_MODEL_TAG = SELECTED_MODEL_TAG
PROVISIONAL_ALTERNATIVE_MODEL_TAG = "qwen3:8b-q4_K_M"
PROVISIONAL_OLLAMA_ENDPOINT = "http://localhost:11434"
PROVISIONAL_NUM_CTX = 4096
PROVISIONAL_TEMPERATURE = 0.1
PROVISIONAL_SEED = 42
PROVISIONAL_THINK = False
PROVISIONAL_MAX_TOKENS = 1536
PROVISIONAL_CHUNK_TOKEN_BUDGET = 2560
PROVISIONAL_ALT_CHUNK_TOKEN_BUDGET = 1024
PROVISIONAL_CHUNK_OVERLAP = 0
PROVISIONAL_MAP_MAX_TOKENS = 256
PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS = 512
PROVISIONAL_FINAL_REDUCE_MAX_TOKENS = 1536
PROVISIONAL_REDUCE_MAX_TOKENS = PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS

ALLOWED_DATASETS = ("book1", "full_book")
ALLOWED_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class GenerationInputPaths:
    """Source document paths eligible for model input.

    Reference summaries are intentionally excluded from this structure to
    prevent accidental data leakage into generation prompts.
    """

    raw_full_book: Path = Path("data/raw/the_brothers_karamazov_full_book.txt")
    clean_full_book: Path = Path("data/documents/the_brothers_karamazov_clean.txt")
    pilot_book1: Path = Path("data/documents/the_brothers_karamazov_book1.txt")

    def get_source_path(self, dataset_name: str) -> Path:
        """Return the generation input document path for a dataset identifier."""
        if dataset_name == "book1":
            return self.pilot_book1
        if dataset_name == "full_book":
            return self.clean_full_book
        raise ConfigValidationError(
            f"Unknown dataset_name {dataset_name!r}. Expected one of {ALLOWED_DATASETS}."
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "raw_full_book": str(self.raw_full_book),
            "clean_full_book": str(self.clean_full_book),
            "pilot_book1": str(self.pilot_book1),
        }


@dataclass(frozen=True)
class EvaluationReferencePaths:
    """Reference summary paths used exclusively for evaluation.

    These files must never be passed to generation prompts or chunking inputs.
    Standardized on lowercase 'the_brothers_karamazov_summary.txt' per Phase 2
    approved decision (see DECISION_LOG.md).
    """

    full_book_summary: Path = Path("data/references/the_brothers_karamazov_summary.txt")
    pilot_book1_summary: Path = Path("data/references/the_brothers_karamazov_book1_summary.txt")

    def get_reference_path(self, dataset_name: str) -> Path:
        """Return the evaluation reference path for a dataset identifier."""
        if dataset_name == "book1":
            return self.pilot_book1_summary
        if dataset_name == "full_book":
            return self.full_book_summary
        raise ConfigValidationError(
            f"Unknown dataset_name {dataset_name!r}. Expected one of {ALLOWED_DATASETS}."
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "full_book_summary": str(self.full_book_summary),
            "pilot_book1_summary": str(self.pilot_book1_summary),
        }


@dataclass(frozen=True)
class DatasetRegistry:
    """Logical container separating generation inputs from evaluation references."""

    generation_inputs: GenerationInputPaths = field(default_factory=GenerationInputPaths)
    evaluation_references: EvaluationReferencePaths = field(
        default_factory=EvaluationReferencePaths
    )

    def resolve_relative_to(self, base_dir: Path) -> DatasetRegistry:
        """Return a copy with relative paths anchored to ``base_dir``."""
        def _anchor(path: Path) -> Path:
            return path if path.is_absolute() else base_dir / path

        return DatasetRegistry(
            generation_inputs=GenerationInputPaths(
                raw_full_book=_anchor(self.generation_inputs.raw_full_book),
                clean_full_book=_anchor(self.generation_inputs.clean_full_book),
                pilot_book1=_anchor(self.generation_inputs.pilot_book1),
            ),
            evaluation_references=EvaluationReferencePaths(
                full_book_summary=_anchor(self.evaluation_references.full_book_summary),
                pilot_book1_summary=_anchor(self.evaluation_references.pilot_book1_summary),
            ),
        )

    def to_dict(self) -> dict[str, dict[str, str]]:
        return {
            "generation_inputs": self.generation_inputs.to_dict(),
            "evaluation_references": self.evaluation_references.to_dict(),
        }


@dataclass(frozen=True)
class ExperimentConfig:
    """Centralized configuration for local Ollama summarization experiments.

    Default values are provisional development settings and must not be
    interpreted as experimentally optimized or final choices.
    """

    model_tag: str = PROVISIONAL_DEFAULT_MODEL_TAG
    ollama_endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT
    num_ctx: int = PROVISIONAL_NUM_CTX
    temperature: float = PROVISIONAL_TEMPERATURE
    seed: int = PROVISIONAL_SEED
    think: bool = PROVISIONAL_THINK
    max_tokens: int = PROVISIONAL_MAX_TOKENS
    chunk_token_budget: int = PROVISIONAL_CHUNK_TOKEN_BUDGET
    chunk_overlap: int = PROVISIONAL_CHUNK_OVERLAP
    map_max_tokens: int = PROVISIONAL_MAP_MAX_TOKENS
    intermediate_reduce_max_tokens: int = PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS
    final_reduce_max_tokens: int = PROVISIONAL_FINAL_REDUCE_MAX_TOKENS
    reduce_max_tokens: int = PROVISIONAL_REDUCE_MAX_TOKENS
    dataset_name: str = "book1"
    experiment_output_dir: Path = Path("experiments")
    datasets: DatasetRegistry = field(default_factory=DatasetRegistry)
    settings_status: str = "provisional_development_defaults"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all configuration parameters and fail clearly on invalid values."""
        errors: list[str] = []

        if not isinstance(self.model_tag, str) or not self.model_tag.strip():
            errors.append("model_tag must be a non-empty string.")
        elif any(ch.isspace() for ch in self.model_tag):
            errors.append("model_tag must not contain whitespace.")

        if not isinstance(self.ollama_endpoint, str) or not self.ollama_endpoint.strip():
            errors.append("ollama_endpoint must be a non-empty URL string.")
        else:
            parsed = urlparse(self.ollama_endpoint)
            if parsed.scheme not in {"http", "https"}:
                errors.append(
                    f"ollama_endpoint must use http or https scheme, got {parsed.scheme!r}."
                )
            host = (parsed.hostname or "").lower()
            if host not in ALLOWED_LOCAL_HOSTS:
                errors.append(
                    "ollama_endpoint must point to a local Ollama host "
                    f"({sorted(ALLOWED_LOCAL_HOSTS)}); cloud/remote endpoints are prohibited "
                    f"(got host {host!r})."
                )
            try:
                _ = parsed.port
            except ValueError as exc:
                errors.append(f"ollama_endpoint has invalid port: {exc}.")

        if isinstance(self.num_ctx, bool) or not isinstance(self.num_ctx, int) or self.num_ctx < 128:
            errors.append("num_ctx must be an integer >= 128.")

        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not (0.0 <= float(self.temperature) <= 2.0)
        ):
            errors.append("temperature must be a number between 0.0 and 2.0 inclusive.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            errors.append("seed must be a non-negative integer.")

        if not isinstance(self.think, bool):
            errors.append("think must be a boolean.")

        for field_name in (
            "max_tokens",
            "chunk_token_budget",
            "map_max_tokens",
            "intermediate_reduce_max_tokens",
            "final_reduce_max_tokens",
            "reduce_max_tokens",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                errors.append(f"{field_name} must be a positive integer.")

        if (
            isinstance(self.chunk_overlap, bool)
            or not isinstance(self.chunk_overlap, int)
            or self.chunk_overlap < 0
        ):
            errors.append("chunk_overlap must be a non-negative integer.")

        # Cross-field constraints (only check when individual numeric fields are valid)
        if not errors:
            if self.chunk_overlap >= self.chunk_token_budget:
                errors.append(
                    f"chunk_overlap ({self.chunk_overlap}) must be strictly less than "
                    f"chunk_token_budget ({self.chunk_token_budget})."
                )
            if self.max_tokens >= self.num_ctx:
                errors.append(
                    f"max_tokens ({self.max_tokens}) must be less than num_ctx ({self.num_ctx})."
                )
            if self.chunk_token_budget >= self.num_ctx:
                errors.append(
                    f"chunk_token_budget ({self.chunk_token_budget}) must be less than "
                    f"num_ctx ({self.num_ctx})."
                )
            if self.map_max_tokens >= self.num_ctx:
                errors.append(
                    f"map_max_tokens ({self.map_max_tokens}) must be less than "
                    f"num_ctx ({self.num_ctx})."
                )
            if self.intermediate_reduce_max_tokens >= self.num_ctx:
                errors.append(
                    f"intermediate_reduce_max_tokens ({self.intermediate_reduce_max_tokens}) "
                    f"must be less than num_ctx ({self.num_ctx})."
                )
            if self.final_reduce_max_tokens >= self.num_ctx:
                errors.append(
                    f"final_reduce_max_tokens ({self.final_reduce_max_tokens}) "
                    f"must be less than num_ctx ({self.num_ctx})."
                )
            if self.reduce_max_tokens >= self.num_ctx:
                errors.append(
                    f"reduce_max_tokens ({self.reduce_max_tokens}) must be less than "
                    f"num_ctx ({self.num_ctx})."
                )
            if self.chunk_token_budget + self.map_max_tokens > self.num_ctx:
                errors.append(
                    f"chunk_token_budget ({self.chunk_token_budget}) + map_max_tokens "
                    f"({self.map_max_tokens}) exceeds num_ctx ({self.num_ctx})."
                )

        if self.dataset_name not in ALLOWED_DATASETS:
            errors.append(
                f"dataset_name must be one of {ALLOWED_DATASETS}, got {self.dataset_name!r}."
            )

        if not isinstance(self.experiment_output_dir, Path) or not str(self.experiment_output_dir).strip():
            errors.append("experiment_output_dir must be a non-empty Path.")

        if not isinstance(self.datasets, DatasetRegistry):
            errors.append("datasets must be a DatasetRegistry instance.")

        if errors:
            raise ConfigValidationError("Invalid ExperimentConfig:\n- " + "\n- ".join(errors))

    def get_generation_input_path(self) -> Path:
        """Return only the generation input path for the selected dataset."""
        return self.datasets.generation_inputs.get_source_path(self.dataset_name)

    def get_evaluation_reference_path(self) -> Path:
        """Return only the evaluation reference path for the selected dataset."""
        return self.datasets.evaluation_references.get_reference_path(self.dataset_name)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return {
            "settings_status": self.settings_status,
            "model_tag": self.model_tag,
            "ollama_endpoint": self.ollama_endpoint,
            "num_ctx": self.num_ctx,
            "temperature": self.temperature,
            "seed": self.seed,
            "think": self.think,
            "max_tokens": self.max_tokens,
            "chunk_token_budget": self.chunk_token_budget,
            "chunk_overlap": self.chunk_overlap,
            "map_max_tokens": self.map_max_tokens,
            "intermediate_reduce_max_tokens": self.intermediate_reduce_max_tokens,
            "final_reduce_max_tokens": self.final_reduce_max_tokens,
            "reduce_max_tokens": self.reduce_max_tokens,
            "dataset_name": self.dataset_name,
            "experiment_output_dir": str(self.experiment_output_dir),
            "datasets": self.datasets.to_dict(),
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize configuration to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)
