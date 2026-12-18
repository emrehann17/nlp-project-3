"""Hierarchical Map-Reduce summarization pipeline, checkpointing, and CLI (Phase 3).

Supports:
- Deterministic dry-run chunking + complete Map request context-budget validation.
- Independent stateless Map summarization with explicit completion checks.
- Multi-level Hierarchical Reduce with strict provenance tracking, non-progress
  and infinite-loop guards, and 100% source-chunk coverage verification.
- Persistent checkpointing and fingerprint-verified safe resumption.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from src.chunking import (
    DocumentChunk,
    chunk_document,
    compute_chunking_statistics,
)
from src.config import (
    ALLOWED_DATASETS,
    ConfigValidationError,
    DatasetRegistry,
    PROVISIONAL_CHUNK_OVERLAP,
    PROVISIONAL_CHUNK_TOKEN_BUDGET,
    PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS,
    PROVISIONAL_MAP_MAX_TOKENS,
    PROVISIONAL_NUM_CTX,
    PROVISIONAL_OLLAMA_ENDPOINT,
    PROVISIONAL_SEED,
    PROVISIONAL_TEMPERATURE,
    SELECTED_MODEL_TAG,
)
from src.environment import get_gpu_info, get_memory_info
from src.ollama_client import (
    GenerationOptions,
    LocalOllamaClient,
    OllamaResponseRecord,
    ensure_not_reference_path,
)
from src.prompts import (
    FINAL_REDUCE_SYSTEM_PROMPT,
    INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
    MAP_SYSTEM_PROMPT,
    build_final_reduce_user_prompt,
    build_intermediate_reduce_user_prompt,
    build_map_user_prompt,
    compute_prompts_fingerprint,
)
from src.tokenizer import (
    ContextBudgetError,
    GGUFBPETokenizer,
    validate_context_budget,
)

DEFAULT_MAX_REDUCTION_DEPTH = 10
ALLOWED_REDUCE_GROUPING_STRATEGIES = ("greedy", "balanced")


class PipelineError(RuntimeError):
    """Base error for Map-Reduce execution failures."""


class ReductionError(PipelineError):
    """Raised when hierarchical reduction cannot safely progress or fit."""


class ResumeValidationError(PipelineError):
    """Raised when resuming an experiment whose fingerprints do not match."""


@dataclass(frozen=True)
class SummaryNode:
    """A summary artifact at level 0 (Map) or level >= 1 (Reduce) with chunk provenance."""

    node_id: str
    level: int
    text: str
    token_count: int
    source_chunk_ids: tuple[str, ...]
    parent_node_ids: tuple[str, ...]
    source_token_weight: int | None = None

    def effective_source_weight(self) -> int:
        """Return original source tokens represented by this node (falls back to token_count)."""
        if self.source_token_weight is not None and self.source_token_weight > 0:
            return self.source_token_weight
        return max(1, self.token_count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level,
            "text": self.text,
            "token_count": self.token_count,
            "source_token_weight": self.effective_source_weight(),
            "word_count": len(self.text.split()),
            "source_chunk_ids": list(self.source_chunk_ids),
            "parent_node_ids": list(self.parent_node_ids),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SummaryNode:
        return cls(
            node_id=str(data["node_id"]),
            level=int(data["level"]),
            text=str(data["text"]),
            token_count=int(data["token_count"]),
            source_chunk_ids=tuple(data["source_chunk_ids"]),
            parent_node_ids=tuple(data["parent_node_ids"]),
            source_token_weight=(
                int(data["source_token_weight"])
                if data.get("source_token_weight") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class MapReduceRunConfig:
    """Explicit immutable configuration for a Phase 3 Map-Reduce run."""

    dataset_name: str = "book1"
    model_tag: str = SELECTED_MODEL_TAG
    ollama_endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT
    num_ctx: int = PROVISIONAL_NUM_CTX
    temperature: float = PROVISIONAL_TEMPERATURE
    seed: int = PROVISIONAL_SEED
    think: bool = False
    chunk_token_budget: int = PROVISIONAL_CHUNK_TOKEN_BUDGET
    overlap_tokens: int = PROVISIONAL_CHUNK_OVERLAP
    map_max_tokens: int = PROVISIONAL_MAP_MAX_TOKENS
    map_retry_max_tokens: int | None = None
    intermediate_reduce_max_tokens: int = PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS
    intermediate_reduce_retry_max_tokens: int | None = None
    final_reduce_max_tokens: int = PROVISIONAL_FINAL_REDUCE_MAX_TOKENS
    final_reduce_retry_max_tokens: int | None = None
    reduce_grouping_strategy: str = "greedy"
    max_reduction_depth: int = DEFAULT_MAX_REDUCTION_DEPTH
    timeout_seconds: float = 600.0

    def __post_init__(self) -> None:
        if self.dataset_name not in ALLOWED_DATASETS:
            raise ConfigValidationError(
                f"dataset_name must be one of {ALLOWED_DATASETS}, got {self.dataset_name!r}."
            )
        if self.reduce_grouping_strategy not in ALLOWED_REDUCE_GROUPING_STRATEGIES:
            raise ConfigValidationError(
                f"reduce_grouping_strategy must be one of {ALLOWED_REDUCE_GROUPING_STRATEGIES}, "
                f"got {self.reduce_grouping_strategy!r}."
            )
        if self.chunk_token_budget <= 0 or self.chunk_token_budget >= self.num_ctx:
            raise ConfigValidationError("chunk_token_budget must be in (0, num_ctx).")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.chunk_token_budget:
            raise ConfigValidationError("overlap_tokens must be in [0, chunk_token_budget).")
        if self.max_reduction_depth < 1:
            raise ConfigValidationError("max_reduction_depth must be >= 1.")
        for name in ("map_max_tokens", "intermediate_reduce_max_tokens", "final_reduce_max_tokens"):
            val = getattr(self, name)
            if val <= 0 or val >= self.num_ctx:
                raise ConfigValidationError(f"{name} must be in (0, num_ctx).")
        for retry_field, base_field in (
            ("map_retry_max_tokens", "map_max_tokens"),
            ("intermediate_reduce_retry_max_tokens", "intermediate_reduce_max_tokens"),
            ("final_reduce_retry_max_tokens", "final_reduce_max_tokens"),
        ):
            rval = getattr(self, retry_field)
            bval = getattr(self, base_field)
            if rval is not None:
                if (
                    isinstance(rval, bool)
                    or not isinstance(rval, int)
                    or rval <= bval
                    or rval >= self.num_ctx
                ):
                    raise ConfigValidationError(
                        f"{retry_field} must be an integer in ({base_field}, num_ctx)."
                    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "model_tag": self.model_tag,
            "ollama_endpoint": self.ollama_endpoint,
            "num_ctx": self.num_ctx,
            "temperature": self.temperature,
            "seed": self.seed,
            "think": self.think,
            "chunk_token_budget": self.chunk_token_budget,
            "overlap_tokens": self.overlap_tokens,
            "map_max_tokens": self.map_max_tokens,
            "map_retry_max_tokens": self.map_retry_max_tokens,
            "intermediate_reduce_max_tokens": self.intermediate_reduce_max_tokens,
            "intermediate_reduce_retry_max_tokens": self.intermediate_reduce_retry_max_tokens,
            "final_reduce_max_tokens": self.final_reduce_max_tokens,
            "final_reduce_retry_max_tokens": self.final_reduce_retry_max_tokens,
            "reduce_grouping_strategy": self.reduce_grouping_strategy,
            "max_reduction_depth": self.max_reduction_depth,
            "timeout_seconds": self.timeout_seconds,
        }


def compute_implementation_fingerprint(base_dir: Path) -> str:
    """Compute a deterministic SHA-256 over the Phase 3 implementation modules."""
    hasher = hashlib.sha256()
    for rel in (
        "src/chunking.py",
        "src/prompts.py",
        "src/map_reduce.py",
        "src/tokenizer.py",
        "src/ollama_client.py",
    ):
        p = base_dir / rel
        hasher.update(rel.encode("utf-8"))
        if p.is_file():
            hasher.update(p.read_bytes())
    return hasher.hexdigest()


def is_complete_generation(resp: OllamaResponseRecord) -> bool:
    """Return True iff the response completed cleanly without truncation or error."""
    return (
        resp.ok
        and resp.done
        and resp.done_reason != "length"
        and resp.status in {"completed", "completed_with_warnings"}
        and bool(resp.content.strip())
    )


def validate_map_chunk_budgets(
    chunks: list[DocumentChunk],
    *,
    tokenizer: GGUFBPETokenizer,
    cfg: MapReduceRunConfig,
) -> dict[str, Any]:
    """Validate complete formatted Map request + reserved output fits num_ctx for every chunk."""
    total = len(chunks)
    max_formatted_prompt = 0
    min_headroom: int | None = None
    failures: list[dict[str, Any]] = []
    per_chunk: list[dict[str, Any]] = []

    for c in chunks:
        user_prompt = build_map_user_prompt(
            chunk_text=c.text,
            chunk_index=c.chunk_index,
            total_chunks=total,
            map_max_tokens=cfg.map_max_tokens,
            book=c.book,
            chapter=c.chapter,
        )
        counts = tokenizer.count_chat_request_tokens(
            system_prompt=MAP_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            think=cfg.think,
        )
        fmt_toks = counts["formatted_prompt_tokens"]
        max_formatted_prompt = max(max_formatted_prompt, fmt_toks)
        try:
            budget = validate_context_budget(
                formatted_prompt_tokens=fmt_toks,
                reserved_output_tokens=cfg.map_max_tokens,
                configured_num_ctx=cfg.num_ctx,
                model_max_context_length=tokenizer.provenance.reported_max_context_length,
            )
            headroom = budget["remaining_headroom_tokens"]
            min_headroom = headroom if min_headroom is None else min(min_headroom, headroom)
            per_chunk.append(
                {
                    "chunk_id": c.chunk_id,
                    "raw_chunk_tokens": c.token_count,
                    "formatted_prompt_tokens": fmt_toks,
                    "reserved_output_tokens": cfg.map_max_tokens,
                    "remaining_headroom_tokens": headroom,
                    "fits": True,
                }
            )
        except ContextBudgetError as exc:
            failures.append({"chunk_id": c.chunk_id, "error": str(exc)})
            per_chunk.append(
                {
                    "chunk_id": c.chunk_id,
                    "raw_chunk_tokens": c.token_count,
                    "formatted_prompt_tokens": fmt_toks,
                    "reserved_output_tokens": cfg.map_max_tokens,
                    "fits": False,
                    "error": str(exc),
                }
            )

    return {
        "all_chunks_fit_num_ctx": len(failures) == 0,
        "configured_num_ctx": cfg.num_ctx,
        "reserved_map_output_tokens": cfg.map_max_tokens,
        "max_formatted_prompt_tokens": max_formatted_prompt,
        "min_remaining_headroom_tokens": min_headroom,
        "failures": failures,
        "per_chunk": per_chunk,
    }


def can_fit_final_reduce(
    nodes: list[SummaryNode],
    *,
    tokenizer: GGUFBPETokenizer,
    cfg: MapReduceRunConfig,
) -> tuple[bool, dict[str, Any]]:
    """Return whether all ``nodes`` fit into a single Final Reduce request."""
    ordered_pairs = [(n.node_id, n.text) for n in nodes]
    user_prompt = build_final_reduce_user_prompt(
        ordered_summaries=ordered_pairs,
        final_reduce_max_tokens=cfg.final_reduce_max_tokens,
    )
    counts = tokenizer.count_chat_request_tokens(
        system_prompt=FINAL_REDUCE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        think=cfg.think,
    )
    try:
        budget = validate_context_budget(
            formatted_prompt_tokens=counts["formatted_prompt_tokens"],
            reserved_output_tokens=cfg.final_reduce_max_tokens,
            configured_num_ctx=cfg.num_ctx,
            model_max_context_length=tokenizer.provenance.reported_max_context_length,
        )
        return True, {**counts, **budget}
    except ContextBudgetError as exc:
        return False, {**counts, "fits": False, "error": str(exc)}


def _group_fits_intermediate_reduce(
    group: list[SummaryNode],
    *,
    level: int,
    group_index: int,
    total_groups: int,
    tokenizer: GGUFBPETokenizer,
    cfg: MapReduceRunConfig,
) -> bool:
    """Return True iff ``group`` strictly satisfies the Intermediate Reduce context budget.

    When ``intermediate_reduce_retry_max_tokens`` is configured (D-019), reserves
    that retry ceiling during grouping so adaptive retries always have full
    headroom under ``num_ctx`` without squeezing ``num_ctx - T_prompt``.
    """
    pairs = [(node.node_id, node.text) for node in group]
    prompt = build_intermediate_reduce_user_prompt(
        ordered_summaries=pairs,
        level=level,
        group_index=group_index,
        total_groups=total_groups,
        intermediate_reduce_max_tokens=cfg.intermediate_reduce_max_tokens,
    )
    counts = tokenizer.count_chat_request_tokens(
        system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
        user_prompt=prompt,
        think=cfg.think,
    )
    reserved_for_grouping = (
        cfg.intermediate_reduce_retry_max_tokens
        if cfg.intermediate_reduce_retry_max_tokens is not None
        else cfg.intermediate_reduce_max_tokens
    )
    try:
        validate_context_budget(
            formatted_prompt_tokens=counts["formatted_prompt_tokens"],
            reserved_output_tokens=reserved_for_grouping,
            configured_num_ctx=cfg.num_ctx,
            model_max_context_length=tokenizer.provenance.reported_max_context_length,
        )
        return True
    except ContextBudgetError:
        return False


def _partition_balanced_k(
    nodes: list[SummaryNode],
    *,
    k: int,
    level: int,
    tokenizer: GGUFBPETokenizer,
    cfg: MapReduceRunConfig,
) -> list[list[SummaryNode]] | None:
    """Partition ``nodes`` into ``k`` contiguous groups balanced by original source token weight.

    Balances represented original source tokens (``node.effective_source_weight()``)
    while strictly verifying that every group's actual formatted summary prompt fits
    inside the Intermediate Reduce context budget.
    """
    n = len(nodes)
    if k <= 0 or k >= n:
        return None

    prefix_weights = [0]
    for node in nodes:
        prefix_weights.append(prefix_weights[-1] + node.effective_source_weight())

    groups: list[list[SummaryNode]] = []
    pos = 0
    for g_idx in range(k):
        remaining_groups = k - g_idx
        if remaining_groups == 1:
            group = nodes[pos:n]
            if not _group_fits_intermediate_reduce(
                group,
                level=level,
                group_index=g_idx,
                total_groups=k,
                tokenizer=tokenizer,
                cfg=cfg,
            ):
                return None
            groups.append(group)
            pos = n
            break

        max_end = n - (remaining_groups - 1)
        remaining_weight = prefix_weights[n] - prefix_weights[pos]
        target_end_weight = prefix_weights[pos] + (remaining_weight / remaining_groups)

        # Find all valid contiguous end indices in [pos + 1, max_end] that fit the budget
        best_end: int | None = None
        best_dist: float | None = None
        for end in range(pos + 1, max_end + 1):
            cand = nodes[pos:end]
            if not _group_fits_intermediate_reduce(
                cand,
                level=level,
                group_index=g_idx,
                total_groups=k,
                tokenizer=tokenizer,
                cfg=cfg,
            ):
                break
            dist = abs(prefix_weights[end] - target_end_weight)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_end = end

        if best_end is None:
            return None

        groups.append(nodes[pos:best_end])
        pos = best_end

    return groups if pos == n and len(groups) == k else None


def group_nodes_for_intermediate_reduce(
    nodes: list[SummaryNode],
    *,
    level: int,
    tokenizer: GGUFBPETokenizer,
    cfg: MapReduceRunConfig,
) -> list[list[SummaryNode]]:
    """Partition ordered ``nodes`` into groups fitting Intermediate Reduce budget.

    Supports both:
    - ``greedy``: original left-to-right greedy packing (preserved from Phase 3).
    - ``balanced``: balanced contiguous k-way partition minimizing group size skew
      while strictly respecting the formatted Intermediate Reduce context budget.

    Raises ``ReductionError`` if any individual node exceeds the context budget
    or if grouping cannot reduce the number of summaries (preventing infinite loops).
    """
    if not nodes:
        raise ReductionError("Cannot group an empty list of summaries.")

    greedy_groups: list[list[SummaryNode]] = []
    idx = 0
    n = len(nodes)

    while idx < n:
        # First verify single node fits on its own
        single_pair = [(nodes[idx].node_id, nodes[idx].text)]
        single_prompt = build_intermediate_reduce_user_prompt(
            ordered_summaries=single_pair,
            level=level,
            group_index=len(greedy_groups),
            total_groups=max(1, n),
            intermediate_reduce_max_tokens=cfg.intermediate_reduce_max_tokens,
        )
        single_counts = tokenizer.count_chat_request_tokens(
            system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
            user_prompt=single_prompt,
            think=cfg.think,
        )
        try:
            validate_context_budget(
                formatted_prompt_tokens=single_counts["formatted_prompt_tokens"],
                reserved_output_tokens=cfg.intermediate_reduce_max_tokens,
                configured_num_ctx=cfg.num_ctx,
                model_max_context_length=tokenizer.provenance.reported_max_context_length,
            )
        except ContextBudgetError as exc:
            raise ReductionError(
                f"Oversized individual intermediate summary {nodes[idx].node_id!r} "
                f"cannot fit intermediate Reduce budget: {exc}"
            ) from exc

        group = [nodes[idx]]
        idx += 1

        while idx < n:
            cand_group = group + [nodes[idx]]
            if _group_fits_intermediate_reduce(
                cand_group,
                level=level,
                group_index=len(greedy_groups),
                total_groups=max(1, n),
                tokenizer=tokenizer,
                cfg=cfg,
            ):
                group = cand_group
                idx += 1
            else:
                break

        greedy_groups.append(group)

    if len(greedy_groups) >= len(nodes):
        raise ReductionError(
            f"Insufficient context budget at reduction level {level}: could not group "
            f"at least 2 summaries together ({len(greedy_groups)} groups for {len(nodes)} summaries)."
        )

    if cfg.reduce_grouping_strategy == "greedy":
        return greedy_groups

    # Balanced strategy: try k = len(greedy_groups), then k + 1 if needed, else fallback to greedy
    for target_k in (len(greedy_groups), len(greedy_groups) + 1):
        if target_k >= len(nodes):
            break
        balanced = _partition_balanced_k(
            nodes,
            k=target_k,
            level=level,
            tokenizer=tokenizer,
            cfg=cfg,
        )
        if balanced is not None:
            return balanced

    return greedy_groups


def _capture_snapshot(client: LocalOllamaClient, model_tag: str) -> dict[str, Any]:
    gpu = get_gpu_info()
    mem = get_memory_info()
    ps_entry: dict[str, Any] | None = None
    try:
        for item in client.get_running_models():
            if item.get("name") == model_tag or item.get("model") == model_tag:
                ps_entry = {
                    "name": item.get("name"),
                    "size_bytes": item.get("size"),
                    "size_vram_bytes": item.get("size_vram"),
                    "loaded_context_length": item.get("context_length"),
                }
                break
    except Exception as exc:
        ps_entry = {"error": str(exc)}

    return {
        "snapshot_type": "post_request_point_in_time_snapshot_not_peak",
        "ollama_ps": ps_entry,
        "gpu": gpu,
        "system_memory": {
            "mem_total_gib": mem.get("mem_total_gib"),
            "mem_available_gib": mem.get("mem_available_gib"),
            "swap_total_gib": mem.get("swap_total_gib"),
        },
    }


def _load_forbidden_reference_snippets(registry: DatasetRegistry) -> tuple[str, ...]:
    snippets: list[str] = []
    for ref_path in (
        registry.evaluation_references.full_book_summary,
        registry.evaluation_references.pilot_book1_summary,
    ):
        if ref_path.is_file():
            txt = ref_path.read_text(encoding="utf-8").strip()
            if len(txt) >= 80:
                snippets.append(txt[:80])
    return tuple(snippets)


def run_dry_run(
    *,
    cfg: MapReduceRunConfig,
    base_dir: Path,
    tokenizer: GGUFBPETokenizer,
) -> dict[str, Any]:
    """Perform tokenization, semantic chunking, coverage, and Map budget validation (no inference)."""
    registry = DatasetRegistry().resolve_relative_to(base_dir)
    source_path = registry.generation_inputs.get_source_path(cfg.dataset_name)
    ensure_not_reference_path(source_path)

    source_text = source_path.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source_tokens = tokenizer.count_tokens(source_text, allow_special_tokens=False)

    chunks = chunk_document(
        source_text,
        tokenizer=tokenizer,
        chunk_token_budget=cfg.chunk_token_budget,
        overlap_tokens=cfg.overlap_tokens,
    )
    stats = compute_chunking_statistics(
        source_text,
        chunks,
        source_token_count=source_tokens,
        chunk_token_budget=cfg.chunk_token_budget,
        overlap_tokens=cfg.overlap_tokens,
    )
    map_budget = validate_map_chunk_budgets(chunks, tokenizer=tokenizer, cfg=cfg)

    return {
        "schema_version": "1.0.0",
        "mode": "dry_run",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": cfg.dataset_name,
        "source_path": str(source_path),
        "source_sha256": source_sha256,
        "config": cfg.to_dict(),
        "tokenizer_provenance": tokenizer.provenance.to_dict(),
        "chunking_statistics": stats,
        "map_request_budget_validation": {
            k: v for k, v in map_budget.items() if k != "per_chunk"
        },
        "chunks_manifest": [c.to_dict(include_text=False) for c in chunks],
    }


def _generate_experiment_id(cfg: MapReduceRunConfig, source_sha256: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = hashlib.sha256(
        f"{cfg.dataset_name}:{cfg.model_tag}:{cfg.chunk_token_budget}:{cfg.overlap_tokens}:{source_sha256}:{ts}".encode(
            "utf-8"
        )
    ).hexdigest()[:8]
    return f"exp_{cfg.dataset_name}_c{cfg.chunk_token_budget}_o{cfg.overlap_tokens}_{ts}_{short}"


def run_map_reduce_experiment(
    *,
    cfg: MapReduceRunConfig,
    base_dir: Path,
    output_root: Path,
    tokenizer: GGUFBPETokenizer,
    client: LocalOllamaClient,
    resume_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute or safely resume a full hierarchical Map-Reduce experiment."""
    registry = DatasetRegistry().resolve_relative_to(base_dir)
    source_path = registry.generation_inputs.get_source_path(cfg.dataset_name)
    ensure_not_reference_path(source_path)

    source_text = source_path.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source_tokens = tokenizer.count_tokens(source_text, allow_special_tokens=False)

    prompts_fp = compute_prompts_fingerprint(
        map_max_tokens=cfg.map_max_tokens,
        intermediate_reduce_max_tokens=cfg.intermediate_reduce_max_tokens,
        final_reduce_max_tokens=cfg.final_reduce_max_tokens,
    )
    impl_fp = compute_implementation_fingerprint(base_dir)

    expected_fingerprints = {
        "source_sha256": source_sha256,
        "model_tag": cfg.model_tag,
        "model_digest": tokenizer.provenance.model_digest,
        "config": cfg.to_dict(),
        "prompts_fingerprint": prompts_fp,
        "implementation_fingerprint": impl_fp,
    }

    prior_manifest: dict[str, Any] | None = None
    if resume_dir is not None:
        exp_dir = resume_dir
        manifest_path = exp_dir / "experiment_manifest.json"
        if not manifest_path.is_file():
            raise ResumeValidationError(f"Cannot resume: missing {manifest_path}")
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_fp = prior_manifest.get("fingerprints", {})
        mismatches = [
            key
            for key, expected_val in expected_fingerprints.items()
            if prior_fp.get(key) != expected_val
        ]
        if mismatches:
            raise ResumeValidationError(
                f"Cannot safely resume {exp_dir}: fingerprint mismatch in {mismatches}."
            )
        experiment_id = prior_manifest["experiment_id"]
    else:
        experiment_id = _generate_experiment_id(cfg, source_sha256)
        exp_dir = output_root / experiment_id
        if exp_dir.exists():
            raise PipelineError(
                f"Experiment directory already exists (refusing to overwrite): {exp_dir}"
            )
        exp_dir.mkdir(parents=True, exist_ok=False)

    chunks = chunk_document(
        source_text,
        tokenizer=tokenizer,
        chunk_token_budget=cfg.chunk_token_budget,
        overlap_tokens=cfg.overlap_tokens,
    )
    chunk_stats = compute_chunking_statistics(
        source_text,
        chunks,
        source_token_count=source_tokens,
        chunk_token_budget=cfg.chunk_token_budget,
        overlap_tokens=cfg.overlap_tokens,
    )
    if not chunk_stats["coverage_verification"]["passed"]:
        raise PipelineError(
            f"Chunk coverage verification failed: {chunk_stats['coverage_verification']['errors']}"
        )

    map_budget = validate_map_chunk_budgets(chunks, tokenizer=tokenizer, cfg=cfg)
    if not map_budget["all_chunks_fit_num_ctx"]:
        raise ContextBudgetError(
            f"One or more Map requests exceed num_ctx: {map_budget['failures']}"
        )

    manifest_path = exp_dir / "experiment_manifest.json"
    chunks_path = exp_dir / "chunks_manifest.json"
    map_path = exp_dir / "map_results.json"
    reduce_path = exp_dir / "reduce_results.json"
    final_path = exp_dir / "final_result.json"

    now_utc = datetime.now(timezone.utc).isoformat()
    preserved_created_at = (
        str(prior_manifest["created_at_utc"])
        if prior_manifest is not None and prior_manifest.get("created_at_utc")
        else now_utc
    )
    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "experiment_id": experiment_id,
        "created_at_utc": preserved_created_at,
        "status": "running",
        "dataset_name": cfg.dataset_name,
        "source_path": str(source_path),
        "fingerprints": expected_fingerprints,
        "tokenizer_provenance": tokenizer.provenance.to_dict(),
        "chunking_statistics": chunk_stats,
        "map_request_budget_validation": {
            k: v for k, v in map_budget.items() if k != "per_chunk"
        },
    }
    if prior_manifest is not None:
        prior_resumes = list(prior_manifest.get("resume_history", []))
        prior_resumes.append(now_utc)
        manifest["resume_history"] = prior_resumes
        for preserved_key in ("manifest_migrations", "migration_history", "prior_fingerprints"):
            if preserved_key in prior_manifest:
                manifest[preserved_key] = prior_manifest[preserved_key]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    chunks_path.write_text(
        json.dumps([c.to_dict(include_text=False) for c in chunks], indent=2) + "\n",
        encoding="utf-8",
    )

    # Load existing checkpoints if resuming
    map_records_by_id: dict[str, dict[str, Any]] = {}
    failed_attempts: list[dict[str, Any]] = []
    if map_path.is_file():
        prior_map = json.loads(map_path.read_text(encoding="utf-8"))
        for rec in prior_map.get("completed", []):
            map_records_by_id[rec["chunk_id"]] = rec
        failed_attempts.extend(prior_map.get("failed_attempts", []))

    # --- MAP PHASE ---
    map_options = GenerationOptions(
        num_ctx=cfg.num_ctx,
        temperature=cfg.temperature,
        seed=cfg.seed,
        num_predict=cfg.map_max_tokens,
        think=cfg.think,
    )

    total_chunks = len(chunks)
    for c in chunks:
        if c.chunk_id in map_records_by_id:
            if verbose:
                print(f"[Map] Reusing completed checkpoint for {c.chunk_id}")
            continue

        if verbose:
            print(f"[Map] Summarizing {c.chunk_id} ({c.chunk_index + 1}/{total_chunks}, {c.token_count} raw tokens)...")

        user_prompt = build_map_user_prompt(
            chunk_text=c.text,
            chunk_index=c.chunk_index,
            total_chunks=total_chunks,
            map_max_tokens=cfg.map_max_tokens,
            book=c.book,
            chapter=c.chapter,
        )
        prompt_counts = tokenizer.count_chat_request_tokens(
            system_prompt=MAP_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            think=cfg.think,
        )
        budget = validate_context_budget(
            formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
            reserved_output_tokens=cfg.map_max_tokens,
            configured_num_ctx=cfg.num_ctx,
            model_max_context_length=tokenizer.provenance.reported_max_context_length,
        )
        resp = client.chat(
            model_tag=cfg.model_tag,
            system_prompt=MAP_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            options=map_options,
        )
        snapshot = _capture_snapshot(client, cfg.model_tag)

        record = {
            "chunk_id": c.chunk_id,
            "chunk_index": c.chunk_index,
            "book": c.book,
            "chapter": c.chapter,
            "raw_chunk_tokens": c.token_count,
            "prompt_token_breakdown": prompt_counts,
            "context_budget_check": budget,
            "effective_num_predict": cfg.map_max_tokens,
            "used_adaptive_budget_retry": False,
            "response": resp.to_dict(),
            "resource_snapshot": snapshot,
            "complete": is_complete_generation(resp),
            "summary_token_count": (
                tokenizer.count_tokens(resp.content, allow_special_tokens=False)
                if resp.content
                else 0
            ),
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        # Adaptive output budget: if truncated at map_max_tokens and map_retry_max_tokens is configured,
        # preserve the truncated attempt in failed_attempts and retry ONCE with map_retry_max_tokens.
        if (
            not record["complete"]
            and resp.done_reason == "length"
            and cfg.map_retry_max_tokens is not None
        ):
            failed_attempts.append(
                {
                    "stage": "map",
                    "retry_triggered": True,
                    "retry_num_predict": cfg.map_retry_max_tokens,
                    **record,
                }
            )
            if verbose:
                print(
                    f"[Map] {c.chunk_id} truncated at {cfg.map_max_tokens} tokens; "
                    f"retrying once with adaptive budget {cfg.map_retry_max_tokens} tokens..."
                )
            retry_budget = validate_context_budget(
                formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
                reserved_output_tokens=cfg.map_retry_max_tokens,
                configured_num_ctx=cfg.num_ctx,
                model_max_context_length=tokenizer.provenance.reported_max_context_length,
            )
            retry_options = GenerationOptions(
                num_ctx=cfg.num_ctx,
                temperature=cfg.temperature,
                seed=cfg.seed,
                num_predict=cfg.map_retry_max_tokens,
                think=cfg.think,
            )
            retry_resp = client.chat(
                model_tag=cfg.model_tag,
                system_prompt=MAP_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                options=retry_options,
            )
            retry_snapshot = _capture_snapshot(client, cfg.model_tag)
            resp = retry_resp
            record = {
                "chunk_id": c.chunk_id,
                "chunk_index": c.chunk_index,
                "book": c.book,
                "chapter": c.chapter,
                "raw_chunk_tokens": c.token_count,
                "prompt_token_breakdown": prompt_counts,
                "context_budget_check": retry_budget,
                "effective_num_predict": cfg.map_retry_max_tokens,
                "used_adaptive_budget_retry": True,
                "response": retry_resp.to_dict(),
                "resource_snapshot": retry_snapshot,
                "complete": is_complete_generation(retry_resp),
                "summary_token_count": (
                    tokenizer.count_tokens(retry_resp.content, allow_special_tokens=False)
                    if retry_resp.content
                    else 0
                ),
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            }

        if not record["complete"]:
            failed_attempts.append({"stage": "map", **record})
            map_path.write_text(
                json.dumps(
                    {
                        "completed": list(map_records_by_id.values()),
                        "failed_attempts": failed_attempts,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            manifest["status"] = "failed"
            manifest["failure_reason"] = (
                f"Map generation incomplete for {c.chunk_id}: status={resp.status}, "
                f"done_reason={resp.done_reason}, error={resp.error}"
            )
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            raise PipelineError(manifest["failure_reason"])

        map_records_by_id[c.chunk_id] = record
        map_path.write_text(
            json.dumps(
                {
                    "completed": [map_records_by_id[ch.chunk_id] for ch in chunks if ch.chunk_id in map_records_by_id],
                    "failed_attempts": failed_attempts,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # Build level-0 SummaryNodes in original narrative order with original source token weights
    current_nodes: list[SummaryNode] = []
    for c in chunks:
        rec = map_records_by_id[c.chunk_id]
        current_nodes.append(
            SummaryNode(
                node_id=f"map_{c.chunk_index + 1:04d}",
                level=0,
                text=rec["response"]["content"].strip(),
                token_count=rec["summary_token_count"],
                source_chunk_ids=(c.chunk_id,),
                parent_node_ids=(c.chunk_id,),
                source_token_weight=c.token_count,
            )
        )

    # --- HIERARCHICAL REDUCE PHASE ---
    reduce_levels: list[dict[str, Any]] = []
    in_progress_level_groups: dict[int, dict[int, dict[str, Any]]] = {}
    def _failed_attempt_key(entry: dict[str, Any]) -> tuple[Any, ...]:
        resp_obj = entry.get("response") if isinstance(entry.get("response"), dict) else {}
        return (
            entry.get("stage"),
            entry.get("chunk_id") or entry.get("node_id"),
            entry.get("recorded_at_utc"),
            entry.get("effective_num_predict"),
            entry.get("retry_triggered"),
            resp_obj.get("eval_count"),
            resp_obj.get("done_reason"),
        )

    if reduce_path.is_file():
        prior_reduce = json.loads(reduce_path.read_text(encoding="utf-8"))
        seen_failed_keys = {_failed_attempt_key(fa) for fa in failed_attempts}
        for fa in prior_reduce.get("failed_attempts", []):
            key = _failed_attempt_key(fa)
            if key not in seen_failed_keys:
                seen_failed_keys.add(key)
                failed_attempts.append(fa)
        for lvl_entry in prior_reduce.get("levels", []):
            if lvl_entry.get("completed_all_groups"):
                reduce_levels.append(lvl_entry)
            else:
                lvl_num = int(lvl_entry["level"])
                in_progress_level_groups[lvl_num] = {
                    int(g["group_index"]): g
                    for g in lvl_entry.get("groups", [])
                    if g.get("complete")
                }
        if reduce_levels:
            last_completed_level = reduce_levels[-1]
            current_nodes = [
                SummaryNode.from_dict(n) for n in last_completed_level["output_nodes"]
            ]

    level = len(reduce_levels) + 1
    inter_options = GenerationOptions(
        num_ctx=cfg.num_ctx,
        temperature=cfg.temperature,
        seed=cfg.seed,
        num_predict=cfg.intermediate_reduce_max_tokens,
        think=cfg.think,
    )
    final_options = GenerationOptions(
        num_ctx=cfg.num_ctx,
        temperature=cfg.temperature,
        seed=cfg.seed,
        num_predict=cfg.final_reduce_max_tokens,
        think=cfg.think,
    )

    while True:
        fits_final, final_check = can_fit_final_reduce(
            current_nodes, tokenizer=tokenizer, cfg=cfg
        )
        if fits_final:
            break

        if level > cfg.max_reduction_depth:
            reason = (
                f"Exceeded max_reduction_depth ({cfg.max_reduction_depth}) with "
                f"{len(current_nodes)} summaries remaining."
            )
            manifest["status"] = "failed"
            manifest["failure_reason"] = reason
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            raise ReductionError(reason)

        try:
            groups = group_nodes_for_intermediate_reduce(
                current_nodes, level=level, tokenizer=tokenizer, cfg=cfg
            )
        except ReductionError as exc:
            manifest["status"] = "failed"
            manifest["failure_reason"] = str(exc)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            raise

        prev_total_tokens = sum(n.token_count for n in current_nodes)
        level_group_records: list[dict[str, Any]] = []
        next_nodes: list[SummaryNode] = []
        cached_groups_for_level = in_progress_level_groups.get(level, {})

        for g_idx, group in enumerate(groups):
            expected_parents = [n.node_id for n in group]
            prior_g = cached_groups_for_level.get(g_idx)
            if prior_g is not None and prior_g.get("parent_node_ids") == expected_parents:
                if verbose:
                    print(
                        f"[Reduce L{level}] Reusing completed checkpoint for "
                        f"Group {g_idx + 1}/{len(groups)} ({prior_g['node_id']})"
                    )
                level_group_records.append(prior_g)
                next_nodes.append(
                    SummaryNode(
                        node_id=str(prior_g["node_id"]),
                        level=level,
                        text=str(prior_g["response"]["content"]).strip(),
                        token_count=int(prior_g["summary_token_count"]),
                        source_chunk_ids=tuple(prior_g["source_chunk_ids"]),
                        parent_node_ids=tuple(prior_g["parent_node_ids"]),
                        source_token_weight=int(prior_g["source_token_weight"]),
                    )
                )
                continue

            if verbose:
                print(
                    f"[Reduce L{level}] Group {g_idx + 1}/{len(groups)} "
                    f"({len(group)} summaries)..."
                )
            pairs = [(node.node_id, node.text) for node in group]
            user_prompt = build_intermediate_reduce_user_prompt(
                ordered_summaries=pairs,
                level=level,
                group_index=g_idx,
                total_groups=len(groups),
                intermediate_reduce_max_tokens=cfg.intermediate_reduce_max_tokens,
            )
            prompt_counts = tokenizer.count_chat_request_tokens(
                system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                think=cfg.think,
            )
            budget = validate_context_budget(
                formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
                reserved_output_tokens=cfg.intermediate_reduce_max_tokens,
                configured_num_ctx=cfg.num_ctx,
                model_max_context_length=tokenizer.provenance.reported_max_context_length,
            )
            resp = client.chat(
                model_tag=cfg.model_tag,
                system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                options=inter_options,
            )
            snapshot = _capture_snapshot(client, cfg.model_tag)
            complete = is_complete_generation(resp)
            out_tokens = (
                tokenizer.count_tokens(resp.content, allow_special_tokens=False)
                if resp.content
                else 0
            )
            contrib_chunks: list[str] = []
            for node in group:
                for cid in node.source_chunk_ids:
                    if cid not in contrib_chunks:
                        contrib_chunks.append(cid)

            group_source_weight = sum(n.effective_source_weight() for n in group)
            node_id = f"reduce_L{level}_{g_idx + 1:04d}"
            g_record = {
                "node_id": node_id,
                "level": level,
                "group_index": g_idx,
                "parent_node_ids": expected_parents,
                "source_chunk_ids": contrib_chunks,
                "source_token_weight": group_source_weight,
                "prompt_token_breakdown": prompt_counts,
                "context_budget_check": budget,
                "effective_num_predict": cfg.intermediate_reduce_max_tokens,
                "used_adaptive_budget_retry": False,
                "response": resp.to_dict(),
                "resource_snapshot": snapshot,
                "complete": complete,
                "summary_token_count": out_tokens,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            }

            # Adaptive Intermediate Reduce retry: if truncated at intermediate_reduce_max_tokens,
            # preserve the truncated attempt and retry ONCE with up to intermediate_reduce_retry_max_tokens
            # (capped to remaining num_ctx headroom so context is never exceeded).
            if (
                not complete
                and resp.done_reason == "length"
                and cfg.intermediate_reduce_retry_max_tokens is not None
            ):
                max_fitting_retry = cfg.num_ctx - prompt_counts["formatted_prompt_tokens"]
                effective_retry_tokens = min(
                    cfg.intermediate_reduce_retry_max_tokens, max_fitting_retry
                )
                if effective_retry_tokens > cfg.intermediate_reduce_max_tokens:
                    failed_attempts.append(
                        {
                            "stage": f"reduce_L{level}",
                            "retry_triggered": True,
                            "retry_num_predict": effective_retry_tokens,
                            **g_record,
                        }
                    )
                    if verbose:
                        print(
                            f"[Reduce L{level}] {node_id} truncated at {cfg.intermediate_reduce_max_tokens} "
                            f"tokens; retrying once with adaptive budget {effective_retry_tokens} tokens..."
                        )
                    retry_budget = validate_context_budget(
                        formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
                        reserved_output_tokens=effective_retry_tokens,
                        configured_num_ctx=cfg.num_ctx,
                        model_max_context_length=tokenizer.provenance.reported_max_context_length,
                    )
                    retry_resp = client.chat(
                        model_tag=cfg.model_tag,
                        system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        options=GenerationOptions(
                            num_ctx=cfg.num_ctx,
                            temperature=cfg.temperature,
                            seed=cfg.seed,
                            num_predict=effective_retry_tokens,
                            think=cfg.think,
                        ),
                    )
                    retry_snapshot = _capture_snapshot(client, cfg.model_tag)
                    resp = retry_resp
                    complete = is_complete_generation(retry_resp)
                    out_tokens = (
                        tokenizer.count_tokens(retry_resp.content, allow_special_tokens=False)
                        if retry_resp.content
                        else 0
                    )
                    g_record = {
                        "node_id": node_id,
                        "level": level,
                        "group_index": g_idx,
                        "parent_node_ids": expected_parents,
                        "source_chunk_ids": contrib_chunks,
                        "source_token_weight": group_source_weight,
                        "prompt_token_breakdown": prompt_counts,
                        "context_budget_check": retry_budget,
                        "effective_num_predict": effective_retry_tokens,
                        "used_adaptive_budget_retry": True,
                        "response": retry_resp.to_dict(),
                        "resource_snapshot": retry_snapshot,
                        "complete": complete,
                        "summary_token_count": out_tokens,
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    }

            if not complete:
                failed_attempts.append({"stage": f"reduce_L{level}", **g_record})
                in_progress_entry = {
                    "level": level,
                    "input_node_count": len(current_nodes),
                    "output_node_count": len(next_nodes),
                    "input_total_tokens": prev_total_tokens,
                    "output_total_tokens": sum(n.token_count for n in next_nodes),
                    "completed_all_groups": False,
                    "groups": level_group_records,
                    "output_nodes": [n.to_dict() for n in next_nodes],
                }
                reduce_path.write_text(
                    json.dumps(
                        {
                            "levels": reduce_levels + ([in_progress_entry] if level_group_records else []),
                            "failed_attempts": failed_attempts,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                reason = (
                    f"Intermediate Reduce L{level} group {g_idx + 1} incomplete: "
                    f"status={resp.status}, done_reason={resp.done_reason}, error={resp.error}"
                )
                manifest["status"] = "failed"
                manifest["failure_reason"] = reason
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                raise ReductionError(reason)

            level_group_records.append(g_record)
            next_nodes.append(
                SummaryNode(
                    node_id=node_id,
                    level=level,
                    text=resp.content.strip(),
                    token_count=out_tokens,
                    source_chunk_ids=tuple(contrib_chunks),
                    parent_node_ids=tuple(expected_parents),
                    source_token_weight=group_source_weight,
                )
            )
            # Per-group checkpoint so interruption mid-level loses at most 1 group
            in_progress_entry = {
                "level": level,
                "input_node_count": len(current_nodes),
                "output_node_count": len(next_nodes),
                "input_total_tokens": prev_total_tokens,
                "output_total_tokens": sum(n.token_count for n in next_nodes),
                "completed_all_groups": False,
                "groups": level_group_records,
                "output_nodes": [n.to_dict() for n in next_nodes],
            }
            reduce_path.write_text(
                json.dumps(
                    {"levels": reduce_levels + [in_progress_entry], "failed_attempts": failed_attempts},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        next_total_tokens = sum(n.token_count for n in next_nodes)
        if len(next_nodes) >= len(current_nodes) and next_total_tokens >= prev_total_tokens:
            reason = (
                f"Reduction level {level} failed to reduce summary count or token volume "
                f"(nodes: {len(current_nodes)} -> {len(next_nodes)}, "
                f"tokens: {prev_total_tokens} -> {next_total_tokens})."
            )
            manifest["status"] = "failed"
            manifest["failure_reason"] = reason
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            raise ReductionError(reason)

        reduce_levels.append(
            {
                "level": level,
                "input_node_count": len(current_nodes),
                "output_node_count": len(next_nodes),
                "input_total_tokens": prev_total_tokens,
                "output_total_tokens": next_total_tokens,
                "completed_all_groups": True,
                "groups": level_group_records,
                "output_nodes": [n.to_dict() for n in next_nodes],
            }
        )
        reduce_path.write_text(
            json.dumps(
                {"levels": reduce_levels, "failed_attempts": failed_attempts},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        current_nodes = next_nodes
        level += 1

    # --- FINAL REDUCE PHASE ---
    if verbose:
        print(f"[Final Reduce] Synthesizing {len(current_nodes)} summaries into final summary...")

    final_pairs = [(n.node_id, n.text) for n in current_nodes]
    final_user_prompt = build_final_reduce_user_prompt(
        ordered_summaries=final_pairs,
        final_reduce_max_tokens=cfg.final_reduce_max_tokens,
    )
    final_prompt_counts = tokenizer.count_chat_request_tokens(
        system_prompt=FINAL_REDUCE_SYSTEM_PROMPT,
        user_prompt=final_user_prompt,
        think=cfg.think,
    )
    final_budget = validate_context_budget(
        formatted_prompt_tokens=final_prompt_counts["formatted_prompt_tokens"],
        reserved_output_tokens=cfg.final_reduce_max_tokens,
        configured_num_ctx=cfg.num_ctx,
        model_max_context_length=tokenizer.provenance.reported_max_context_length,
    )
    final_resp = client.chat(
        model_tag=cfg.model_tag,
        system_prompt=FINAL_REDUCE_SYSTEM_PROMPT,
        user_prompt=final_user_prompt,
        options=final_options,
    )
    final_snapshot = _capture_snapshot(client, cfg.model_tag)
    final_effective_num_predict = cfg.final_reduce_max_tokens
    final_used_retry = False

    if (
        not is_complete_generation(final_resp)
        and final_resp.done_reason == "length"
        and cfg.final_reduce_retry_max_tokens is not None
    ):
        max_fitting_final = cfg.num_ctx - final_prompt_counts["formatted_prompt_tokens"]
        effective_final_retry = min(cfg.final_reduce_retry_max_tokens, max_fitting_final)
        if effective_final_retry > cfg.final_reduce_max_tokens:
            failed_attempts.append(
                {
                    "stage": "final_reduce",
                    "retry_triggered": True,
                    "retry_num_predict": effective_final_retry,
                    "response": final_resp.to_dict(),
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            if verbose:
                print(
                    f"[Final Reduce] truncated at {cfg.final_reduce_max_tokens} tokens; "
                    f"retrying once with adaptive budget {effective_final_retry} tokens..."
                )
            final_budget = validate_context_budget(
                formatted_prompt_tokens=final_prompt_counts["formatted_prompt_tokens"],
                reserved_output_tokens=effective_final_retry,
                configured_num_ctx=cfg.num_ctx,
                model_max_context_length=tokenizer.provenance.reported_max_context_length,
            )
            final_resp = client.chat(
                model_tag=cfg.model_tag,
                system_prompt=FINAL_REDUCE_SYSTEM_PROMPT,
                user_prompt=final_user_prompt,
                options=GenerationOptions(
                    num_ctx=cfg.num_ctx,
                    temperature=cfg.temperature,
                    seed=cfg.seed,
                    num_predict=effective_final_retry,
                    think=cfg.think,
                ),
            )
            final_snapshot = _capture_snapshot(client, cfg.model_tag)
            final_effective_num_predict = effective_final_retry
            final_used_retry = True

    final_contrib_chunks: list[str] = []
    for n in current_nodes:
        for cid in n.source_chunk_ids:
            if cid not in final_contrib_chunks:
                final_contrib_chunks.append(cid)

    expected_chunk_ids = [c.chunk_id for c in chunks]
    all_chunks_represented = final_contrib_chunks == expected_chunk_ids

    if not is_complete_generation(final_resp) or not all_chunks_represented:
        reason = (
            f"Final Reduce failed: complete={is_complete_generation(final_resp)}, "
            f"all_chunks_represented={all_chunks_represented}, "
            f"status={final_resp.status}, done_reason={final_resp.done_reason}, "
            f"error={final_resp.error}"
        )
        manifest["status"] = "failed"
        manifest["failure_reason"] = reason
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        raise PipelineError(reason)

    final_summary_text = final_resp.content.strip()
    final_summary_tokens = tokenizer.count_tokens(final_summary_text, allow_special_tokens=False)

    # Aggregate runtime & token usage across all stages
    all_stage_responses: list[dict[str, Any]] = [
        map_records_by_id[c.chunk_id]["response"] for c in chunks
    ]
    for lvl in reduce_levels:
        for grp in lvl["groups"]:
            all_stage_responses.append(grp["response"])
    all_stage_responses.append(final_resp.to_dict())

    total_prompt_eval_tokens = sum(r.get("prompt_eval_count") or 0 for r in all_stage_responses)
    total_generated_tokens = sum(r.get("eval_count") or 0 for r in all_stage_responses)
    total_duration_s = round(
        sum((r.get("total_duration_ns") or 0) for r in all_stage_responses) / 1e9, 3
    )

    final_result = {
        "schema_version": "1.0.0",
        "experiment_id": experiment_id,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "dataset_name": cfg.dataset_name,
        "source_path": str(source_path),
        "source_sha256": source_sha256,
        "source_token_count": source_tokens,
        "config": cfg.to_dict(),
        "chunk_count": len(chunks),
        "intermediate_reduce_levels": len(reduce_levels),
        "all_source_chunks_represented": all_chunks_represented,
        "contributing_source_chunk_ids": final_contrib_chunks,
        "final_reduce_request": {
            "parent_node_ids": [n.node_id for n in current_nodes],
            "prompt_token_breakdown": final_prompt_counts,
            "context_budget_check": final_budget,
            "effective_num_predict": final_effective_num_predict,
            "used_adaptive_budget_retry": final_used_retry,
            "response": final_resp.to_dict(),
            "resource_snapshot": final_snapshot,
        },
        "final_summary": {
            "text": final_summary_text,
            "token_count": final_summary_tokens,
            "word_count": len(final_summary_text.split()),
        },
        "totals": {
            "total_llm_requests": len(all_stage_responses),
            "map_requests": len(chunks),
            "intermediate_reduce_requests": sum(len(lvl["groups"]) for lvl in reduce_levels),
            "final_reduce_requests": 1,
            "total_prompt_eval_tokens": total_prompt_eval_tokens,
            "total_generated_tokens": total_generated_tokens,
            "total_duration_seconds": total_duration_s,
        },
    }

    final_path.write_text(json.dumps(final_result, indent=2) + "\n", encoding="utf-8")
    manifest["status"] = "completed"
    manifest["completed_at_utc"] = final_result["completed_at_utc"]
    manifest["totals"] = final_result["totals"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "experiment_id": experiment_id,
        "experiment_dir": str(exp_dir),
        "status": "completed",
        "totals": final_result["totals"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 3 semantic token-aware chunking and hierarchical Map-Reduce CLI."
    )
    parser.add_argument("--dataset", choices=ALLOWED_DATASETS, default="book1")
    parser.add_argument("--model", default=SELECTED_MODEL_TAG)
    parser.add_argument("--endpoint", default=PROVISIONAL_OLLAMA_ENDPOINT)
    parser.add_argument("--num-ctx", type=int, default=PROVISIONAL_NUM_CTX)
    parser.add_argument("--temperature", type=float, default=PROVISIONAL_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=PROVISIONAL_SEED)
    parser.add_argument("--chunk-budget", type=int, default=PROVISIONAL_CHUNK_TOKEN_BUDGET)
    parser.add_argument("--overlap", type=int, default=PROVISIONAL_CHUNK_OVERLAP)
    parser.add_argument("--map-max-tokens", type=int, default=PROVISIONAL_MAP_MAX_TOKENS)
    parser.add_argument(
        "--map-retry-max-tokens",
        type=int,
        default=None,
        help="Optional adaptive one-time retry budget (e.g., 384) if a Map chunk hits done_reason='length'.",
    )
    parser.add_argument(
        "--intermediate-reduce-max-tokens",
        type=int,
        default=PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS,
    )
    parser.add_argument(
        "--intermediate-reduce-retry-max-tokens",
        type=int,
        default=None,
        help="Optional adaptive one-time retry budget (e.g., 768) for Intermediate Reduce truncation.",
    )
    parser.add_argument(
        "--final-reduce-max-tokens",
        type=int,
        default=PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    )
    parser.add_argument(
        "--final-reduce-retry-max-tokens",
        type=int,
        default=None,
        help="Optional adaptive one-time retry budget (e.g., 2048) for Final Reduce truncation.",
    )
    parser.add_argument(
        "--reduce-grouping",
        choices=ALLOWED_REDUCE_GROUPING_STRATEGIES,
        default="greedy",
        help="Intermediate Reduce grouping strategy: 'greedy' (original) or 'balanced'.",
    )
    parser.add_argument("--max-reduction-depth", type=int, default=DEFAULT_MAX_REDUCTION_DEPTH)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run tokenization, semantic chunking, and Map context-budget validation without inference.",
    )
    parser.add_argument(
        "--dry-run-output",
        type=Path,
        default=None,
        help="Optional path to save dry-run JSON report.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to an existing experiment directory to safely resume.",
    )
    args = parser.parse_args(argv)

    cfg = MapReduceRunConfig(
        dataset_name=args.dataset,
        model_tag=args.model,
        ollama_endpoint=args.endpoint,
        num_ctx=args.num_ctx,
        temperature=args.temperature,
        seed=args.seed,
        think=False,
        chunk_token_budget=args.chunk_budget,
        overlap_tokens=args.overlap,
        map_max_tokens=args.map_max_tokens,
        map_retry_max_tokens=args.map_retry_max_tokens,
        intermediate_reduce_max_tokens=args.intermediate_reduce_max_tokens,
        intermediate_reduce_retry_max_tokens=args.intermediate_reduce_retry_max_tokens,
        final_reduce_max_tokens=args.final_reduce_max_tokens,
        final_reduce_retry_max_tokens=args.final_reduce_retry_max_tokens,
        reduce_grouping_strategy=args.reduce_grouping,
        max_reduction_depth=args.max_reduction_depth,
    )

    tokenizer = GGUFBPETokenizer.from_ollama(cfg.model_tag, endpoint=cfg.ollama_endpoint)

    if args.dry_run:
        report = run_dry_run(cfg=cfg, base_dir=args.base_dir, tokenizer=tokenizer)
        rendered = json.dumps(report, indent=2)
        if args.dry_run_output is not None:
            args.dry_run_output.parent.mkdir(parents=True, exist_ok=True)
            args.dry_run_output.write_text(rendered + "\n", encoding="utf-8")
            print(f"Dry-run report written to {args.dry_run_output}")
        else:
            print(rendered)
        return 0 if report["map_request_budget_validation"]["all_chunks_fit_num_ctx"] else 1

    registry = DatasetRegistry().resolve_relative_to(args.base_dir)
    forbidden = _load_forbidden_reference_snippets(registry)
    client = LocalOllamaClient(
        endpoint=cfg.ollama_endpoint,
        timeout_seconds=cfg.timeout_seconds,
        forbidden_reference_substrings=forbidden,
    )

    summary = run_map_reduce_experiment(
        cfg=cfg,
        base_dir=args.base_dir,
        output_root=args.output_dir,
        tokenizer=tokenizer,
        client=client,
        resume_dir=args.resume,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
