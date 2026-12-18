"""Naive truncated-document baseline for NLP Project III (Phase 4).

Summarizes only a deterministic contiguous prefix of the source document in a
single local Ollama request, explicitly logging intentional truncation and exact
token coverage. Never relies on silent Ollama truncation and never accesses
evaluation reference summaries.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from src.config import (
    ALLOWED_DATASETS,
    ConfigValidationError,
    DatasetRegistry,
    PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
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
    ensure_not_reference_path,
)
from src.prompts import target_word_range_for_token_budget
from src.tokenizer import GGUFBPETokenizer, validate_context_budget

SENTENCE_END_RE = re.compile(r'[.!?]["”’\')\]]*(?:\s+|$)')

BASELINE_SYSTEM_PROMPT = (
    "You are a precise literary summarization assistant producing a single-pass "
    "master summary from the supplied source text. Synthesize ONLY the provided "
    "source text into one cohesive, comprehensive English summary.\n"
    "Rules:\n"
    "- Maintain strict chronological progression from beginning to end.\n"
    "- Preserve major plot developments, character identities and relationships, motivations, causal connections, and unresolved conflicts.\n"
    "- Preserve uncertainty and differing accounts instead of turning them into established facts.\n"
    "- Eliminate redundancy without inventing transitional events or adding outside knowledge.\n"
    "- Write clear, well-structured English paragraphs with no meta-commentary."
)


def build_baseline_user_prompt(*, prefix_text: str, final_max_tokens: int) -> str:
    """Adapt the final summarization prompt to raw truncated source input."""
    low_w, high_w = target_word_range_for_token_budget(final_max_tokens)
    return (
        f"Summarize the following source text into a single cohesive summary of "
        f"approximately {low_w}-{high_w} words. Preserve chronological progression, "
        f"key events, character identities and relationships, motivations, causal links, "
        f"unresolved conflicts, and uncertainty, relying strictly on the text provided:\n\n"
        f"{prefix_text}"
    )


@dataclass(frozen=True)
class TruncatedPrefixSelection:
    """Deterministic contiguous prefix selected within a strict context budget."""

    prefix_text: str
    start_char: int
    end_char: int
    end_line: int
    total_source_chars: int
    total_source_tokens: int
    supplied_prefix_tokens: int
    omitted_source_tokens: int
    token_coverage_percent: float
    char_coverage_percent: float
    formatted_prompt_tokens: int
    reserved_output_tokens: int
    configured_num_ctx: int
    remaining_headroom_tokens: int
    ended_on_sentence_boundary: bool
    intentional_truncation: bool
    prefix_sha256: str

    def to_dict(self, include_text: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "start_char": self.start_char,
            "end_char": self.end_char,
            "end_line": self.end_line,
            "total_source_chars": self.total_source_chars,
            "total_source_tokens": self.total_source_tokens,
            "supplied_prefix_tokens": self.supplied_prefix_tokens,
            "omitted_source_tokens": self.omitted_source_tokens,
            "token_coverage_percent": self.token_coverage_percent,
            "char_coverage_percent": self.char_coverage_percent,
            "formatted_prompt_tokens": self.formatted_prompt_tokens,
            "reserved_output_tokens": self.reserved_output_tokens,
            "configured_num_ctx": self.configured_num_ctx,
            "remaining_headroom_tokens": self.remaining_headroom_tokens,
            "ended_on_sentence_boundary": self.ended_on_sentence_boundary,
            "intentional_truncation": self.intentional_truncation,
            "prefix_sha256": self.prefix_sha256,
        }
        if include_text:
            out["prefix_text"] = self.prefix_text
        return out


def select_truncated_prefix(
    source_text: str,
    *,
    tokenizer: GGUFBPETokenizer,
    num_ctx: int = PROVISIONAL_NUM_CTX,
    final_max_tokens: int = PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    think: bool = False,
) -> TruncatedPrefixSelection:
    """Select the longest contiguous prefix of ``source_text`` fitting ``num_ctx``.

    Accounts for system instructions, user prompt wrapper, chat template, special
    tokens, and ``final_max_tokens``. Prefers ending at a complete sentence
    boundary near the context limit.
    """
    if not source_text or not source_text.strip():
        raise ConfigValidationError("source_text must be non-empty.")
    if final_max_tokens <= 0 or final_max_tokens >= num_ctx:
        raise ConfigValidationError("final_max_tokens must be in (0, num_ctx).")

    total_source_tokens = tokenizer.count_tokens(source_text, allow_special_tokens=False)
    max_prompt_tokens = num_ctx - final_max_tokens

    def _formatted_tokens_for(end_pos: int) -> int:
        prompt = build_baseline_user_prompt(
            prefix_text=source_text[:end_pos],
            final_max_tokens=final_max_tokens,
        )
        return tokenizer.count_chat_request_tokens(
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=prompt,
            think=think,
        )["formatted_prompt_tokens"]

    # Check if the entire document fits without truncation
    full_fmt_tokens = _formatted_tokens_for(len(source_text))
    if full_fmt_tokens <= max_prompt_tokens:
        chosen_end = len(source_text)
        ended_on_sentence = True
        intentional_truncation = False
    else:
        intentional_truncation = True
        # Binary search largest character offset fitting max_prompt_tokens
        lo = 1
        hi = len(source_text)
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if _formatted_tokens_for(mid) <= max_prompt_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best <= 0:
            raise ConfigValidationError(
                f"Context budget ({num_ctx}) with reserved output ({final_max_tokens}) "
                "cannot fit even 1 character of source text."
            )

        # Prefer snapping back to the latest complete sentence boundary >= 85% of best
        min_sentence_pos = int(best * 0.85)
        sentence_end_pos: int | None = None
        for m in SENTENCE_END_RE.finditer(source_text[:best]):
            if m.end() <= best and m.end() >= min_sentence_pos:
                sentence_end_pos = m.end()

        if sentence_end_pos is not None:
            chosen_end = sentence_end_pos
            ended_on_sentence = True
        else:
            # Fallback to last whitespace boundary if available
            ws_pos = max(
                source_text[:best].rfind(" "),
                source_text[:best].rfind("\n"),
                source_text[:best].rfind("\t"),
            )
            chosen_end = ws_pos if ws_pos >= min_sentence_pos else best
            ended_on_sentence = False

    prefix_text = source_text[:chosen_end].rstrip()
    chosen_end = len(prefix_text)

    # Strict final budget validation (never rely on silent Ollama truncation)
    final_user_prompt = build_baseline_user_prompt(
        prefix_text=prefix_text,
        final_max_tokens=final_max_tokens,
    )
    prompt_counts = tokenizer.count_chat_request_tokens(
        system_prompt=BASELINE_SYSTEM_PROMPT,
        user_prompt=final_user_prompt,
        think=think,
    )
    budget = validate_context_budget(
        formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
        reserved_output_tokens=final_max_tokens,
        configured_num_ctx=num_ctx,
        model_max_context_length=tokenizer.provenance.reported_max_context_length,
    )

    supplied_tokens = tokenizer.count_tokens(prefix_text, allow_special_tokens=False)
    omitted_tokens = max(0, total_source_tokens - supplied_tokens)

    return TruncatedPrefixSelection(
        prefix_text=prefix_text,
        start_char=0,
        end_char=chosen_end,
        end_line=source_text[:chosen_end].count("\n") + 1,
        total_source_chars=len(source_text),
        total_source_tokens=total_source_tokens,
        supplied_prefix_tokens=supplied_tokens,
        omitted_source_tokens=omitted_tokens,
        token_coverage_percent=round((supplied_tokens / total_source_tokens) * 100.0, 4),
        char_coverage_percent=round((chosen_end / len(source_text)) * 100.0, 4),
        formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
        reserved_output_tokens=final_max_tokens,
        configured_num_ctx=num_ctx,
        remaining_headroom_tokens=budget["remaining_headroom_tokens"],
        ended_on_sentence_boundary=ended_on_sentence,
        intentional_truncation=intentional_truncation,
        prefix_sha256=hashlib.sha256(prefix_text.encode("utf-8")).hexdigest(),
    )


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


def run_truncated_baseline(
    *,
    dataset_name: str = "book1",
    model_tag: str = SELECTED_MODEL_TAG,
    endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
    num_ctx: int = PROVISIONAL_NUM_CTX,
    temperature: float = PROVISIONAL_TEMPERATURE,
    seed: int = PROVISIONAL_SEED,
    final_max_tokens: int = PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    think: bool = False,
    base_dir: Path = Path("."),
    output_root: Path = Path("experiments"),
    tokenizer: GGUFBPETokenizer | None = None,
    client: LocalOllamaClient | None = None,
) -> dict[str, Any]:
    """Execute the single-pass naive truncated baseline and persist all artifacts."""
    if dataset_name not in ALLOWED_DATASETS:
        raise ConfigValidationError(
            f"dataset_name must be one of {ALLOWED_DATASETS}, got {dataset_name!r}."
        )

    registry = DatasetRegistry().resolve_relative_to(base_dir)
    source_path = registry.generation_inputs.get_source_path(dataset_name)
    ensure_not_reference_path(source_path)

    source_text = source_path.read_text(encoding="utf-8")
    source_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest()

    tok = tokenizer or GGUFBPETokenizer.from_ollama(model_tag, endpoint=endpoint)
    ollama_client = client or LocalOllamaClient(
        endpoint=endpoint,
        timeout_seconds=600.0,
        forbidden_reference_substrings=_load_forbidden_reference_snippets(registry),
    )

    selection = select_truncated_prefix(
        source_text,
        tokenizer=tok,
        num_ctx=num_ctx,
        final_max_tokens=final_max_tokens,
        think=think,
    )

    user_prompt = build_baseline_user_prompt(
        prefix_text=selection.prefix_text,
        final_max_tokens=final_max_tokens,
    )
    options = GenerationOptions(
        num_ctx=num_ctx,
        temperature=temperature,
        seed=seed,
        num_predict=final_max_tokens,
        think=think,
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = hashlib.sha256(
        f"baseline:{dataset_name}:{model_tag}:{num_ctx}:{source_sha256}:{ts}".encode("utf-8")
    ).hexdigest()[:8]
    experiment_id = f"exp_baseline_{dataset_name}_ctx{num_ctx}_{ts}_{short}"
    exp_dir = output_root / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=False)

    resp = ollama_client.chat(
        model_tag=model_tag,
        system_prompt=BASELINE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        options=options,
    )
    snapshot = _capture_snapshot(ollama_client, model_tag)

    summary_text = resp.content.strip()
    summary_tokens = tok.count_tokens(summary_text, allow_special_tokens=False) if summary_text else 0
    is_complete = (
        resp.ok
        and resp.done
        and resp.done_reason != "length"
        and resp.status in {"completed", "completed_with_warnings"}
        and bool(summary_text)
    )

    result = {
        "schema_version": "1.0.0",
        "method": "naive_truncated_baseline",
        "experiment_id": experiment_id,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed" if is_complete else "failed",
        "dataset_name": dataset_name,
        "source_path": str(source_path),
        "source_sha256": source_sha256,
        "config": {
            "dataset_name": dataset_name,
            "model_tag": model_tag,
            "ollama_endpoint": endpoint,
            "num_ctx": num_ctx,
            "temperature": temperature,
            "seed": seed,
            "think": think,
            "final_max_tokens": final_max_tokens,
        },
        "tokenizer_provenance": tok.provenance.to_dict(),
        "truncation": selection.to_dict(include_text=False),
        "methodological_note": (
            "Source text was intentionally truncated to fit a single context window. "
            "Missing middle and end information reflects explicit input truncation, "
            "NOT attention-related Lost in the Middle."
        ),
        "response": resp.to_dict(),
        "resource_snapshot": snapshot,
        "final_summary": {
            "text": summary_text,
            "token_count": summary_tokens,
            "word_count": len(summary_text.split()) if summary_text else 0,
            "sha256": hashlib.sha256(summary_text.encode("utf-8")).hexdigest()
            if summary_text
            else None,
        },
        "totals": {
            "total_llm_requests": 1,
            "total_prompt_eval_tokens": resp.prompt_eval_count or 0,
            "total_generated_tokens": resp.eval_count or 0,
            "total_duration_seconds": round((resp.total_duration_ns or 0) / 1e9, 3),
        },
    }

    out_path = exp_dir / "baseline_result.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    return {
        "experiment_id": experiment_id,
        "experiment_dir": str(exp_dir),
        "result_path": str(out_path),
        "status": result["status"],
        "truncation": selection.to_dict(include_text=False),
        "totals": result["totals"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 single-pass naive truncated baseline."
    )
    parser.add_argument("--dataset", choices=ALLOWED_DATASETS, default="book1")
    parser.add_argument("--model", default=SELECTED_MODEL_TAG)
    parser.add_argument("--endpoint", default=PROVISIONAL_OLLAMA_ENDPOINT)
    parser.add_argument("--num-ctx", type=int, default=PROVISIONAL_NUM_CTX)
    parser.add_argument("--temperature", type=float, default=PROVISIONAL_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=PROVISIONAL_SEED)
    parser.add_argument(
        "--final-max-tokens",
        type=int,
        default=PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    )
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    args = parser.parse_args(argv)

    summary = run_truncated_baseline(
        dataset_name=args.dataset,
        model_tag=args.model,
        endpoint=args.endpoint,
        num_ctx=args.num_ctx,
        temperature=args.temperature,
        seed=args.seed,
        final_max_tokens=args.final_max_tokens,
        think=False,
        base_dir=args.base_dir,
        output_root=args.output_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
