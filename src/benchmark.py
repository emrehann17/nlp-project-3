"""Phase 2 tokenization reporting, excerpt selection, and controlled benchmarking.

Provides:
- Exact GGUF tokenization & context-window analysis for candidate models.
- Bounded Ollama prompt-token cross-checking.
- Deterministic paragraph-boundary excerpt selection from Book I.
- Sequential single-model controlled summarization benchmark with resource snapshots.
- Anonymized human-review report generation with unfilled rubric tables.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
from typing import Any

from src.config import (
    DatasetRegistry,
    PROVISIONAL_ALTERNATIVE_MODEL_TAG,
    PROVISIONAL_DEFAULT_MODEL_TAG,
    PROVISIONAL_NUM_CTX,
    PROVISIONAL_OLLAMA_ENDPOINT,
    PROVISIONAL_SEED,
    PROVISIONAL_TEMPERATURE,
)
from src.environment import get_gpu_info, get_memory_info
from src.ollama_client import (
    GenerationOptions,
    LocalOllamaClient,
    ensure_not_reference_path,
)
from src.tokenizer import (
    GGUFBPETokenizer,
    analyze_document_context,
    validate_context_budget,
)

BENCHMARK_NUM_PREDICT = 384
BENCHMARK_REPETITIONS = 2
GRANITE_CANDIDATE_MODEL_TAG = "granite4.2:8b-q4_K_M"
BENCHMARK_CANDIDATE_MODELS: tuple[str, ...] = (
    PROVISIONAL_DEFAULT_MODEL_TAG,
    PROVISIONAL_ALTERNATIVE_MODEL_TAG,
    GRANITE_CANDIDATE_MODEL_TAG,
)
BLINDED_LABELS: tuple[str, ...] = ("Model Alpha", "Model Beta", "Model Gamma", "Model Delta")

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a careful literary summarization assistant. Summarize only the "
    "provided excerpt in clear, coherent English. Preserve important events, "
    "character relationships, relevant motivations, and causal relationships. "
    "Do not include unsupported information, outside knowledge, or events not "
    "present in the provided excerpt. Write a coherent summary of approximately "
    "120 to 160 words."
)


def build_summarization_user_prompt(excerpt_text: str) -> str:
    """Build the source-grounded user prompt without book title or references."""
    return (
        "Summarize the following excerpt in approximately 120-160 words, "
        "relying strictly on the text provided:\n\n"
        f"{excerpt_text}"
    )


@dataclass(frozen=True)
class SelectedExcerpt:
    """A deterministically selected contiguous paragraph excerpt from Book I."""

    excerpt_id: str
    target_tokens: int
    start_anchor: str
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    sha256: str
    char_count: int
    whitespace_word_count: int
    paragraph_count: int
    text: str
    token_counts_by_model: dict[str, int]

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "excerpt_id": self.excerpt_id,
            "target_tokens": self.target_tokens,
            "start_anchor": self.start_anchor,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "sha256": self.sha256,
            "char_count": self.char_count,
            "whitespace_word_count": self.whitespace_word_count,
            "paragraph_count": self.paragraph_count,
            "token_counts_by_model": dict(self.token_counts_by_model),
        }
        if include_text:
            out["text"] = self.text
        return out


def select_paragraph_excerpt(
    source_text: str,
    *,
    excerpt_id: str,
    start_anchor: str,
    target_tokens: int,
    primary_tokenizer: GGUFBPETokenizer,
    all_tokenizers: dict[str, GGUFBPETokenizer],
) -> SelectedExcerpt:
    """Deterministically select a contiguous paragraph excerpt starting at ``start_anchor``.

    Accumulates complete paragraphs separated by blank lines until adding the
    next paragraph moves further away from ``target_tokens`` than stopping.
    """
    anchor_match = re.search(rf"(?m)^{re.escape(start_anchor)}\r?$", source_text)
    if anchor_match is None:
        raise ValueError(f"Start anchor {start_anchor!r} not found in source text.")

    start_char = anchor_match.start()
    tail = source_text[start_char:]

    # Locate paragraph spans relative to tail (separated by one or more blank lines)
    para_spans: list[tuple[int, int]] = []
    pos = 0
    for sep in re.finditer(r"\r?\n[ \t]*\r?\n+", tail):
        if sep.start() > pos:
            para_spans.append((pos, sep.start()))
        pos = sep.end()
    if pos < len(tail):
        para_spans.append((pos, len(tail)))

    if not para_spans:
        raise ValueError(f"No paragraphs found after anchor {start_anchor!r}.")

    best_end_rel = para_spans[0][1]
    best_para_count = 1
    best_diff: int | None = None

    for idx, (_, para_end) in enumerate(para_spans, start=1):
        candidate = tail[:para_end].rstrip()
        tok_count = primary_tokenizer.count_tokens(candidate, allow_special_tokens=False)
        diff = abs(tok_count - target_tokens)

        if best_diff is None or diff <= best_diff:
            best_diff = diff
            best_end_rel = len(candidate)
            best_para_count = idx

        # Once we exceed target_tokens and distance starts growing, stop deterministically
        if tok_count >= target_tokens and best_diff is not None and diff > best_diff:
            break

    excerpt_text = tail[:best_end_rel]
    end_char = start_char + len(excerpt_text)
    start_line = source_text[:start_char].count("\n") + 1
    end_line = source_text[:end_char].count("\n") + 1

    tok_counts = {
        tag: tok.count_tokens(excerpt_text, allow_special_tokens=False)
        for tag, tok in all_tokenizers.items()
    }

    return SelectedExcerpt(
        excerpt_id=excerpt_id,
        target_tokens=target_tokens,
        start_anchor=start_anchor,
        start_char=start_char,
        end_char=end_char,
        start_line=start_line,
        end_line=end_line,
        sha256=hashlib.sha256(excerpt_text.encode("utf-8")).hexdigest(),
        char_count=len(excerpt_text),
        whitespace_word_count=len(excerpt_text.split()),
        paragraph_count=best_para_count,
        text=excerpt_text,
        token_counts_by_model=tok_counts,
    )


def select_book1_excerpts(
    book1_text: str,
    tokenizers: dict[str, GGUFBPETokenizer],
    primary_model_tag: str = PROVISIONAL_DEFAULT_MODEL_TAG,
) -> list[SelectedExcerpt]:
    """Select three non-overlapping Book I excerpts (~512, ~1536, ~2560 tokens)."""
    primary_tok = tokenizers[primary_model_tag]
    specs = (
        ("excerpt_512", "Chapter I.", 512),
        ("excerpt_1536", "Chapter II.", 1536),
        ("excerpt_2560", "Chapter IV.", 2560),
    )
    return [
        select_paragraph_excerpt(
            book1_text,
            excerpt_id=eid,
            start_anchor=anchor,
            target_tokens=target,
            primary_tokenizer=primary_tok,
            all_tokenizers=tokenizers,
        )
        for eid, anchor, target in specs
    ]


def _private_tokenizer_probes(book1_text: str) -> tuple[str, str]:
    """Recover the two historical prose probes from the private pilot copy."""
    # These offsets refer only to the whitespace-joined calibration text.
    # Chunking and all document token counts still use the original input.
    prose = " ".join(book1_text.split())
    short, medium = prose[71:149] + ".", prose[1287:1563]
    expected = (
        "fcc5141cf8944217435020107d0444a5e7bc02db2bcf209432f5e91973784fde",
        "29c930b6c88b4c33d637573c89fe388577e6b6b691a1331a1ac91089f1520457",
    )
    if tuple(hashlib.sha256(s.encode("utf-8")).hexdigest() for s in (short, medium)) != expected:
        raise ValueError("Book I does not reproduce the historical tokenizer probes.")
    return short, medium


def cross_check_tokenizer_with_ollama(
    *,
    book1_text: str,
    tokenizer: GGUFBPETokenizer,
    client: LocalOllamaClient,
    model_tag: str,
    num_ctx: int = PROVISIONAL_NUM_CTX,
) -> list[dict[str, Any]]:
    """Cross-check local GGUF tokenizer counts against Ollama prompt_eval_count.

    Uses distinct bounded test prompts (never the full novel) with num_predict=1
    and think=False so template overhead and exact token counts can be verified.
    """
    short, medium = _private_tokenizer_probes(book1_text)
    test_cases = [
        (
            "short_ascii",
            "Reply with OK.",
            short,
        ),
        (
            "unicode_punctuation_newlines",
            "Summarize briefly.",
            "Adelaïda Ivanovna Miüsov’s action—with “romantic” quotes, [1] footnote marker, and numbers 1826—was unexpected.\n\nSecond paragraph here.",
        ),
        (
            "medium_prose",
            SUMMARIZATION_SYSTEM_PROMPT,
            build_summarization_user_prompt(medium),
        ),
    ]

    opts = GenerationOptions(
        num_ctx=num_ctx,
        temperature=0.0,
        seed=42,
        num_predict=1,
        think=False,
    )

    results: list[dict[str, Any]] = []
    for case_id, sys_prompt, usr_prompt in test_cases:
        predicted = tokenizer.count_chat_request_tokens(
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            think=False,
        )
        resp = client.chat(
            model_tag=model_tag,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            options=opts,
        )
        ollama_count = resp.prompt_eval_count
        diff = (
            ollama_count - predicted["formatted_prompt_tokens"]
            if ollama_count is not None
            else None
        )
        results.append(
            {
                "case_id": case_id,
                "predicted_formatted_prompt_tokens": predicted["formatted_prompt_tokens"],
                "predicted_system_raw_tokens": predicted["system_raw_tokens"],
                "predicted_user_raw_tokens": predicted["user_raw_tokens"],
                "predicted_template_overhead_tokens": predicted[
                    "template_and_special_overhead_tokens"
                ],
                "ollama_prompt_eval_count": ollama_count,
                "ollama_cached_tokens": resp.cached_tokens,
                "token_count_difference": diff,
                "exact_match": diff == 0,
                "status": resp.status,
                "error": resp.error,
            }
        )
    return results


def _capture_resource_snapshot(client: LocalOllamaClient, model_tag: str) -> dict[str, Any]:
    """Capture post-request GPU, system memory, swap, and Ollama /api/ps snapshots."""
    gpu = get_gpu_info()
    mem = get_memory_info()
    swap_total = mem.get("swap_total_kb")
    swap_free = mem.get("swap_free_kb")
    swap_used_gib = (
        round((swap_total - swap_free) / (1024 * 1024), 3)
        if isinstance(swap_total, int) and isinstance(swap_free, int)
        else None
    )

    ps_entry: dict[str, Any] | None = None
    try:
        for item in client.get_running_models():
            if item.get("name") == model_tag or item.get("model") == model_tag:
                size_total = item.get("size")
                size_vram = item.get("size_vram")
                gpu_pct: float | None = None
                cpu_pct: float | None = None
                if isinstance(size_total, int) and size_total > 0 and isinstance(size_vram, int):
                    gpu_pct = round((size_vram / size_total) * 100.0, 2)
                    cpu_pct = round(100.0 - gpu_pct, 2)
                ps_entry = {
                    "name": item.get("name"),
                    "size_bytes": size_total,
                    "size_vram_bytes": size_vram,
                    "gpu_percent": gpu_pct,
                    "cpu_percent": cpu_pct,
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
            "swap_used_gib": swap_used_gib,
        },
    }


def compute_aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate runtime and throughput statistics over measured records."""
    completed = [r for r in records if r.get("response", {}).get("ok")]

    def _stats(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "min": None, "max": None, "mean": None}
        return {
            "count": len(values),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "mean": round(statistics.mean(values), 4),
        }

    prompt_rates = [
        r["response"]["prompt_tokens_per_sec"]
        for r in completed
        if r["response"].get("prompt_tokens_per_sec") is not None
    ]
    eval_rates = [
        r["response"]["eval_tokens_per_sec"]
        for r in completed
        if r["response"].get("eval_tokens_per_sec") is not None
    ]
    total_durations_s = [
        r["response"]["total_duration_ns"] / 1e9
        for r in completed
        if r["response"].get("total_duration_ns") is not None
    ]
    eval_counts = [
        float(r["response"]["eval_count"])
        for r in completed
        if r["response"].get("eval_count") is not None
    ]
    summary_words = [
        float(len(r["response"]["content"].split()))
        for r in completed
        if r["response"].get("content")
    ]

    return {
        "total_measured_requests": len(records),
        "successful_requests": len(completed),
        "failed_requests": len(records) - len(completed),
        "prompt_tokens_per_sec": _stats(prompt_rates),
        "eval_tokens_per_sec": _stats(eval_rates),
        "total_duration_seconds": _stats(total_durations_s),
        "generated_tokens": _stats(eval_counts),
        "summary_word_count": _stats(summary_words),
    }


def generate_anonymized_review_markdown(
    *,
    excerpts: list[dict[str, Any]],
    measured_runs: list[dict[str, Any]],
    model_order: tuple[str, ...],
) -> tuple[str, dict[str, str]]:
    """Generate an anonymized Markdown review sheet and a separate blinding key.

    Supports 2 or more candidate models (Model Alpha, Model Beta, Model Gamma, ...).
    Never includes SparkNotes reference summaries or model identities in the
    review document, and leaves all human evaluation score cells unfilled.
    """
    if len(model_order) < 2 or len(model_order) > len(BLINDED_LABELS):
        raise ValueError(f"Unsupported number of models for blinding: {len(model_order)}.")

    anon_labels = BLINDED_LABELS[: len(model_order)]
    blinding_map = {label: tag for label, tag in zip(anon_labels, model_order)}
    reverse_map = {v: k for k, v in blinding_map.items()}
    labels_joined = ", ".join(f"**{lbl}**" for lbl in anon_labels)

    lines: list[str] = [
        "# Phase 2 Anonymized Human Quality Review",
        "",
        f"This document supports blind human evaluation of the {len(anon_labels)} candidate models on identical Book I excerpts.",
        "SparkNotes reference summaries are intentionally excluded from this review and from model selection.",
        f"Model identities are blinded as {labels_joined} (see separate blinding key file after scoring).",
        "",
        "## Scoring Rubric (Defined Prior to Human Assessment)",
        "",
        "Score each dimension from **1 (Poor)** to **5 (Excellent)**:",
        "",
        "| Dimension | 1 (Poor) | 3 (Acceptable) | 5 (Excellent) |",
        "|---|---|---|---|",
        "| **Factual accuracy** | Multiple factual errors or contradictions with excerpt | Mostly accurate with minor imprecision | Fully faithful to excerpt facts |",
        "| **Important information retention** | Misses central events or key developments | Captures main idea but omits notable details | Captures all major events and key points |",
        "| **Character relationship accuracy** | Confuses characters or relationships | Main relationships right with minor omissions | All relevant character relationships accurate |",
        "| **Unsupported claims / hallucinations** *(5 = none)* | Substantial outside knowledge or invented details | Minor unsupported inference or extrapolation | Zero unsupported claims or outside details |",
        "| **Coherence and readability** | Disjointed, repetitive, or hard to follow | Clear overall with minor flow issues | Concise, well-structured, natural prose |",
        "",
        "---",
        "",
    ]

    header_cols = " | ".join(f"{lbl} (1–5)" for lbl in anon_labels)
    sep_cols = " | ".join("---:" for _ in anon_labels)
    empty_cols = " | ".join("" for _ in anon_labels)
    pref_cols = " | ".join(f"[ ] {lbl.split()[-1]}" for lbl in anon_labels)

    for ex in excerpts:
        eid = ex["excerpt_id"]
        lines.append(f"## {eid} (Target: ~{ex['target_tokens']} tokens)")
        lines.append("")
        lines.append(
            f"- **Source location**: Book I lines {ex['start_line']}–{ex['end_line']} "
            f"(chars {ex['start_char']}–{ex['end_char']}), {ex['paragraph_count']} paragraphs, "
            f"{ex['whitespace_word_count']} words"
        )
        lines.append(f"- **SHA-256**: `{ex['sha256']}`")
        lines.append("")
        lines.append("### Source Excerpt")
        lines.append("")
        lines.append("```text")
        lines.append(ex["text"])
        lines.append("```")
        lines.append("")

        for anon_label in anon_labels:
            real_model = blinding_map[anon_label]
            reps = [
                r
                for r in measured_runs
                if r["excerpt_id"] == eid and r["model_tag"] == real_model
            ]
            reps.sort(key=lambda r: r["repetition"])
            lines.append(f"### {anon_label} — Generated Summary")
            lines.append("")
            if not reps:
                lines.append("_No output recorded._")
            else:
                rep1 = reps[0]["response"]
                word_cnt = len(rep1["content"].split()) if rep1["content"] else 0
                lines.append(
                    f"- **Repetition 1 status**: `{rep1['status']}` "
                    f"({word_cnt} words, {rep1['eval_count']} tokens)"
                )
                if len(reps) > 1:
                    rep2 = reps[1]["response"]
                    identical = rep1["content"] == rep2["content"]
                    lines.append(
                        f"- **Repetition 2 repeatability**: "
                        f"{'Identical to Repetition 1' if identical else 'Differs from Repetition 1'}"
                    )
                lines.append("")
                lines.append(rep1["content"] or "_Empty response._")
                if len(reps) > 1 and reps[1]["response"]["content"] != rep1["content"]:
                    lines.append("")
                    lines.append(f"**{anon_label} — Repetition 2 (differed from Repetition 1):**")
                    lines.append("")
                    lines.append(reps[1]["response"]["content"] or "_Empty response._")
            lines.append("")

        lines.extend(
            [
                f"### Human Evaluation Form — {eid} (Unfilled)",
                "",
                f"| Dimension | {header_cols} | Notes |",
                f"|---|{sep_cols}|---|",
                f"| Factual accuracy | {empty_cols} | |",
                f"| Important information retention | {empty_cols} | |",
                f"| Character relationship accuracy | {empty_cols} | |",
                f"| Unsupported claims / hallucinations (5 = none) | {empty_cols} | |",
                f"| Coherence and readability | {empty_cols} | |",
                f"| **Excerpt preference** | {pref_cols} | [ ] Tie |",
                "",
                "---",
                "",
            ]
        )

    overall_choices = "  ".join(f"[ ] {lbl}" for lbl in anon_labels) + "  [ ] Undecided"
    lines.extend(
        [
            "## Overall Human Decision (Unfilled)",
            "",
            f"- **Preferred model (blinded)**: {overall_choices}",
            "- **Human rationale**:",
            "",
            "> _(To be completed by the human researcher after unblinding and reviewing runtime trade-offs.)_",
            "",
        ]
    )

    return "\n".join(lines), {
        "blinding_map": blinding_map,
        "reverse_map": reverse_map,
    }


def run_phase2_pipeline(
    *,
    base_dir: Path,
    endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
    num_ctx: int = PROVISIONAL_NUM_CTX,
    temperature: float = PROVISIONAL_TEMPERATURE,
    seed: int = PROVISIONAL_SEED,
    num_predict: int = BENCHMARK_NUM_PREDICT,
    repetitions: int = BENCHMARK_REPETITIONS,
) -> dict[str, Any]:
    """Execute Phase 2 tokenization analysis and controlled model benchmark."""
    registry = DatasetRegistry().resolve_relative_to(base_dir)
    clean_path = registry.generation_inputs.clean_full_book
    book1_path = registry.generation_inputs.pilot_book1
    ensure_not_reference_path(clean_path)
    ensure_not_reference_path(book1_path)

    clean_text = clean_path.read_text(encoding="utf-8")
    book1_text = book1_path.read_text(encoding="utf-8")

    # Load forbidden reference substrings so client guards against any accidental leakage
    forbidden_snippets: list[str] = []
    for ref_path in (
        registry.evaluation_references.full_book_summary,
        registry.evaluation_references.pilot_book1_summary,
    ):
        if ref_path.is_file():
            ref_txt = ref_path.read_text(encoding="utf-8").strip()
            if len(ref_txt) >= 80:
                forbidden_snippets.append(ref_txt[:80])

    client = LocalOllamaClient(
        endpoint=endpoint,
        timeout_seconds=600.0,
        forbidden_reference_substrings=tuple(forbidden_snippets),
    )

    # 1. Load exact GGUF tokenizers for both candidates
    tokenizers: dict[str, GGUFBPETokenizer] = {}
    for model_tag in BENCHMARK_CANDIDATE_MODELS:
        tokenizers[model_tag] = GGUFBPETokenizer.from_ollama(model_tag, endpoint=endpoint)

    # 2. Exact document token counts & context-window analysis
    tokenization_by_model: dict[str, Any] = {}
    for model_tag, tok in tokenizers.items():
        clean_tokens = tok.count_tokens(clean_text, allow_special_tokens=False)
        book1_tokens = tok.count_tokens(book1_text, allow_special_tokens=False)
        max_ctx = tok.provenance.reported_max_context_length or 0

        # Unload other model before cross-check
        for other in BENCHMARK_CANDIDATE_MODELS:
            if other != model_tag:
                client.unload_model(other)

        cross_checks = cross_check_tokenizer_with_ollama(
            book1_text=book1_text,
            tokenizer=tok,
            client=client,
            model_tag=model_tag,
            num_ctx=num_ctx,
        )

        tokenization_by_model[model_tag] = {
            "provenance": tok.provenance.to_dict(),
            "special_token_policy": {
                "raw_document": "allow_special_tokens=False; add_bos follows GGUF add_bos_token (False)",
                "formatted_request": "allow_special_tokens=True; model chat template control tokens encoded as single special IDs",
            },
            "context_window_parameters": {
                "model_reported_max_context": max_ctx,
                "ollama_default_context": None,
                "ollama_default_context_note": (
                    "OLLAMA_CONTEXT_LENGTH is not set in the local shell and model parameters "
                    "do not declare a static num_ctx override; explicit num_ctx=4096 is always passed."
                ),
                "provisional_configured_num_ctx": num_ctx,
            },
            "documents": {
                "clean_full_book": {
                    "path": str(clean_path),
                    "raw_document_tokens": clean_tokens,
                    "context_analysis": analyze_document_context(
                        document_tokens=clean_tokens,
                        configured_num_ctx=num_ctx,
                        model_max_context_length=max_ctx,
                    ),
                },
                "pilot_book1": {
                    "path": str(book1_path),
                    "raw_document_tokens": book1_tokens,
                    "context_analysis": analyze_document_context(
                        document_tokens=book1_tokens,
                        configured_num_ctx=num_ctx,
                        model_max_context_length=max_ctx,
                    ),
                },
            },
            "ollama_cross_check": {
                "all_exact_matches": all(c["exact_match"] for c in cross_checks),
                "cases": cross_checks,
            },
        }

    # Check whether both models' embedded vocab/merges are identical
    m0, m1 = BENCHMARK_CANDIDATE_MODELS
    tok_report = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_share_identical_gguf_vocab_and_merges": (
            tokenizers[m0].provenance.tokens_sha256 == tokenizers[m1].provenance.tokens_sha256
            and tokenizers[m0].provenance.merges_sha256 == tokenizers[m1].provenance.merges_sha256
        ),
        "note_on_chat_templates": (
            "Although both Qwen3 models share identical GGUF vocabulary and BPE merges, "
            "their Ollama chat templates differ (qwen3:8b-q4_K_M injects ' /no_think' and "
            "'<think>\\n\\n</think>\\n\\n' when think=false, whereas qwen3:4b-instruct-2507-q4_K_M "
            "uses a standard ChatML template)."
        ),
        "models": tokenization_by_model,
    }

    tok_report_path = base_dir / "data/manifests/tokenization_report_phase2.json"
    tok_report_path.parent.mkdir(parents=True, exist_ok=True)
    tok_report_path.write_text(json.dumps(tok_report, indent=2) + "\n", encoding="utf-8")

    # 3. Deterministic Book I excerpt selection
    excerpts = select_book1_excerpts(book1_text, tokenizers, primary_model_tag=m0)

    # 4. Controlled sequential summarization benchmark
    gen_options = GenerationOptions(
        num_ctx=num_ctx,
        temperature=temperature,
        seed=seed,
        num_predict=num_predict,
        think=False,
    )

    warmup_records: list[dict[str, Any]] = []
    measured_runs: list[dict[str, Any]] = []

    for model_tag in BENCHMARK_CANDIDATE_MODELS:
        # Ensure only one model is loaded at a time
        for other in BENCHMARK_CANDIDATE_MODELS:
            if other != model_tag:
                client.unload_model(other)

        tok = tokenizers[model_tag]
        max_ctx = tok.provenance.reported_max_context_length

        # Warm-up request (separated from measured runs)
        warmup_resp = client.chat(
            model_tag=model_tag,
            system_prompt="You are a concise assistant.",
            user_prompt="Reply with the single word READY.",
            options=GenerationOptions(
                num_ctx=num_ctx,
                temperature=0.0,
                seed=seed,
                num_predict=8,
                think=False,
            ),
        )
        warmup_records.append(
            {
                "model_tag": model_tag,
                "model_digest": tok.provenance.model_digest,
                "is_warmup": True,
                "response": warmup_resp.to_dict(),
                "resource_snapshot": _capture_resource_snapshot(client, model_tag),
            }
        )

        # Measured runs: 3 excerpts x repetitions
        for ex in excerpts:
            user_prompt = build_summarization_user_prompt(ex.text)
            prompt_counts = tok.count_chat_request_tokens(
                system_prompt=SUMMARIZATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                think=False,
            )
            budget_check = validate_context_budget(
                formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
                reserved_output_tokens=num_predict,
                configured_num_ctx=num_ctx,
                model_max_context_length=max_ctx,
            )

            for rep in range(1, repetitions + 1):
                resp = client.chat(
                    model_tag=model_tag,
                    system_prompt=SUMMARIZATION_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    options=gen_options,
                )
                snapshot = _capture_resource_snapshot(client, model_tag)
                measured_runs.append(
                    {
                        "model_tag": model_tag,
                        "model_digest": tok.provenance.model_digest,
                        "excerpt_id": ex.excerpt_id,
                        "target_tokens": ex.target_tokens,
                        "repetition": rep,
                        "is_warmup": False,
                        "request_parameters": {
                            "num_ctx": num_ctx,
                            "temperature": temperature,
                            "seed": seed,
                            "num_predict": num_predict,
                            "think": False,
                        },
                        "document_tokens": ex.token_counts_by_model[model_tag],
                        "prompt_token_breakdown": prompt_counts,
                        "context_budget_check": budget_check,
                        "response": resp.to_dict(),
                        "resource_snapshot": snapshot,
                    }
                )

    # Unload last model cleanly after benchmark
    for model_tag in BENCHMARK_CANDIDATE_MODELS:
        client.unload_model(model_tag)

    # Aggregate statistics per model
    aggregates_by_model = {
        tag: compute_aggregate_metrics([r for r in measured_runs if r["model_tag"] == tag])
        for tag in BENCHMARK_CANDIDATE_MODELS
    }

    benchmark_report = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_settings": {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
            "think": False,
            "repetitions_per_excerpt": repetitions,
            "system_prompt": SUMMARIZATION_SYSTEM_PROMPT,
        },
        "repeatability_notice": (
            "Two repetitions per excerpt use identical seed=42 to measure runtime "
            "and repeatability, NOT independent statistical samples."
        ),
        "excerpts": [ex.to_dict(include_text=True) for ex in excerpts],
        "warmup_runs": warmup_records,
        "measured_runs": measured_runs,
        "aggregates_by_model": aggregates_by_model,
    }

    bench_path = base_dir / "experiments/phase2_benchmark_results.json"
    bench_path.parent.mkdir(parents=True, exist_ok=True)
    bench_path.write_text(json.dumps(benchmark_report, indent=2) + "\n", encoding="utf-8")

    # 5. Anonymized human review document & separate blinding key
    # Sort by digest so Alpha/Beta assignment is deterministic and blinded
    blinded_order = tuple(
        sorted(
            BENCHMARK_CANDIDATE_MODELS,
            key=lambda tag: tokenizers[tag].provenance.model_digest or tag,
        )
    )
    review_md, blinding_key = generate_anonymized_review_markdown(
        excerpts=[ex.to_dict(include_text=True) for ex in excerpts],
        measured_runs=measured_runs,
        model_order=tuple(blinded_order),
    )
    review_path = base_dir / "reports/phase2_human_review_anonymized.md"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(review_md + "\n", encoding="utf-8")

    key_path = base_dir / "experiments/phase2_blinding_key.json"
    key_path.write_text(json.dumps(blinding_key, indent=2) + "\n", encoding="utf-8")

    return {
        "tokenization_report_path": str(tok_report_path),
        "benchmark_results_path": str(bench_path),
        "human_review_path": str(review_path),
        "blinding_key_path": str(key_path),
    }


def add_model_to_phase2(
    *,
    model_tag: str,
    base_dir: Path,
    endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
    num_ctx: int = PROVISIONAL_NUM_CTX,
    temperature: float = PROVISIONAL_TEMPERATURE,
    seed: int = PROVISIONAL_SEED,
    num_predict: int = BENCHMARK_NUM_PREDICT,
    repetitions: int = BENCHMARK_REPETITIONS,
) -> dict[str, Any]:
    """Evaluate a newly added candidate model using the exact existing Phase 2 excerpts and merge results."""
    tok_report_path = base_dir / "data/manifests/tokenization_report_phase2.json"
    bench_path = base_dir / "experiments/phase2_benchmark_results.json"
    review_path = base_dir / "reports/phase2_human_review_anonymized.md"
    key_path = base_dir / "experiments/phase2_blinding_key.json"

    tok_report = json.loads(tok_report_path.read_text(encoding="utf-8"))
    bench_report = json.loads(bench_path.read_text(encoding="utf-8"))

    registry = DatasetRegistry().resolve_relative_to(base_dir)
    clean_path = registry.generation_inputs.clean_full_book
    book1_path = registry.generation_inputs.pilot_book1
    ensure_not_reference_path(clean_path)
    ensure_not_reference_path(book1_path)

    clean_text = clean_path.read_text(encoding="utf-8")
    book1_text = book1_path.read_text(encoding="utf-8")

    forbidden_snippets: list[str] = []
    for ref_path in (
        registry.evaluation_references.full_book_summary,
        registry.evaluation_references.pilot_book1_summary,
    ):
        if ref_path.is_file():
            ref_txt = ref_path.read_text(encoding="utf-8").strip()
            if len(ref_txt) >= 80:
                forbidden_snippets.append(ref_txt[:80])

    client = LocalOllamaClient(
        endpoint=endpoint,
        timeout_seconds=600.0,
        forbidden_reference_substrings=tuple(forbidden_snippets),
    )

    # Unload all currently running models so only the new model is loaded
    for running in client.get_running_models():
        rname = running.get("name") or running.get("model")
        if rname and rname != model_tag:
            client.unload_model(rname)

    tok = GGUFBPETokenizer.from_ollama(model_tag, endpoint=endpoint)
    max_ctx = tok.provenance.reported_max_context_length or 0

    clean_tokens = tok.count_tokens(clean_text, allow_special_tokens=False)
    book1_tokens = tok.count_tokens(book1_text, allow_special_tokens=False)
    cross_checks = cross_check_tokenizer_with_ollama(
        book1_text=book1_text,
        tokenizer=tok,
        client=client,
        model_tag=model_tag,
        num_ctx=num_ctx,
    )

    tok_report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    tok_report["models"][model_tag] = {
        "provenance": tok.provenance.to_dict(),
        "special_token_policy": {
            "raw_document": "allow_special_tokens=False; add_bos follows GGUF add_bos_token (False)",
            "formatted_request": "allow_special_tokens=True; model chat template control tokens encoded as single special IDs",
        },
        "context_window_parameters": {
            "model_reported_max_context": max_ctx,
            "ollama_default_context": None,
            "ollama_default_context_note": (
                "OLLAMA_CONTEXT_LENGTH is not set in the local shell and model parameters "
                "do not declare a static num_ctx override; explicit num_ctx=4096 is always passed."
            ),
            "provisional_configured_num_ctx": num_ctx,
        },
        "documents": {
            "clean_full_book": {
                "path": str(clean_path),
                "raw_document_tokens": clean_tokens,
                "context_analysis": analyze_document_context(
                    document_tokens=clean_tokens,
                    configured_num_ctx=num_ctx,
                    model_max_context_length=max_ctx,
                ),
            },
            "pilot_book1": {
                "path": str(book1_path),
                "raw_document_tokens": book1_tokens,
                "context_analysis": analyze_document_context(
                    document_tokens=book1_tokens,
                    configured_num_ctx=num_ctx,
                    model_max_context_length=max_ctx,
                ),
            },
        },
        "ollama_cross_check": {
            "all_exact_matches": all(c["exact_match"] for c in cross_checks),
            "cases": cross_checks,
        },
    }

    # Update cross-model vocab/merges comparison flag across all models in report
    token_hashes = {
        m["provenance"]["tokens_sha256"] for m in tok_report["models"].values()
    }
    merge_hashes = {
        m["provenance"]["merges_sha256"] for m in tok_report["models"].values()
    }
    tok_report["models_share_identical_gguf_vocab_and_merges"] = (
        len(token_hashes) == 1 and len(merge_hashes) == 1
    )
    tok_report["note_on_chat_templates"] = (
        "Qwen3 8B and Qwen3 4B Instruct share identical GGUF vocabulary/merges (151,936 tokens) "
        "with different chat templates (21 vs. 13 overhead tokens), whereas granite4.2:8b-q4_K_M "
        "uses a distinct Granite GGUF BPE tokenizer (100,352 tokens, granite-docling GPT-2 pre-tokenizer) "
        "and a Granite Jinja2 template (15 overhead tokens with think=false)."
    )
    tok_report_path.write_text(json.dumps(tok_report, indent=2) + "\n", encoding="utf-8")

    # Add exact Granite token counts to the existing 3 excerpts (preserving exact excerpt text)
    for ex in bench_report["excerpts"]:
        ex["token_counts_by_model"][model_tag] = tok.count_tokens(
            ex["text"], allow_special_tokens=False
        )

    # Remove any prior runs for model_tag if re-running cleanly
    bench_report["warmup_runs"] = [
        w for w in bench_report["warmup_runs"] if w["model_tag"] != model_tag
    ]
    bench_report["measured_runs"] = [
        m for m in bench_report["measured_runs"] if m["model_tag"] != model_tag
    ]

    # Warm-up request
    warmup_resp = client.chat(
        model_tag=model_tag,
        system_prompt="You are a concise assistant.",
        user_prompt="Reply with the single word READY.",
        options=GenerationOptions(
            num_ctx=num_ctx,
            temperature=0.0,
            seed=seed,
            num_predict=8,
            think=False,
        ),
    )
    bench_report["warmup_runs"].append(
        {
            "model_tag": model_tag,
            "model_digest": tok.provenance.model_digest,
            "is_warmup": True,
            "response": warmup_resp.to_dict(),
            "resource_snapshot": _capture_resource_snapshot(client, model_tag),
        }
    )

    gen_options = GenerationOptions(
        num_ctx=num_ctx,
        temperature=temperature,
        seed=seed,
        num_predict=num_predict,
        think=False,
    )

    new_measured: list[dict[str, Any]] = []
    for ex in bench_report["excerpts"]:
        user_prompt = build_summarization_user_prompt(ex["text"])
        prompt_counts = tok.count_chat_request_tokens(
            system_prompt=SUMMARIZATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            think=False,
        )
        budget_check = validate_context_budget(
            formatted_prompt_tokens=prompt_counts["formatted_prompt_tokens"],
            reserved_output_tokens=num_predict,
            configured_num_ctx=num_ctx,
            model_max_context_length=max_ctx,
        )

        for rep in range(1, repetitions + 1):
            resp = client.chat(
                model_tag=model_tag,
                system_prompt=SUMMARIZATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                options=gen_options,
            )
            snapshot = _capture_resource_snapshot(client, model_tag)
            new_measured.append(
                {
                    "model_tag": model_tag,
                    "model_digest": tok.provenance.model_digest,
                    "excerpt_id": ex["excerpt_id"],
                    "target_tokens": ex["target_tokens"],
                    "repetition": rep,
                    "is_warmup": False,
                    "request_parameters": {
                        "num_ctx": num_ctx,
                        "temperature": temperature,
                        "seed": seed,
                        "num_predict": num_predict,
                        "think": False,
                    },
                    "document_tokens": ex["token_counts_by_model"][model_tag],
                    "prompt_token_breakdown": prompt_counts,
                    "context_budget_check": budget_check,
                    "response": resp.to_dict(),
                    "resource_snapshot": snapshot,
                }
            )

    client.unload_model(model_tag)

    bench_report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    bench_report["measured_runs"].extend(new_measured)
    bench_report["aggregates_by_model"][model_tag] = compute_aggregate_metrics(new_measured)
    bench_path.write_text(json.dumps(bench_report, indent=2) + "\n", encoding="utf-8")

    # Regenerate 3-way blinded human review sheet sorted deterministically by digest
    all_models = list(tok_report["models"].keys())
    blinded_order = tuple(
        sorted(
            all_models,
            key=lambda tag: tok_report["models"][tag]["provenance"].get("model_digest") or tag,
        )
    )
    review_md, blinding_key = generate_anonymized_review_markdown(
        excerpts=bench_report["excerpts"],
        measured_runs=bench_report["measured_runs"],
        model_order=blinded_order,
    )
    review_path.write_text(review_md + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(blinding_key, indent=2) + "\n", encoding="utf-8")

    return {
        "added_model": model_tag,
        "tokenization_report_path": str(tok_report_path),
        "benchmark_results_path": str(bench_path),
        "human_review_path": str(review_path),
        "blinding_key_path": str(key_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 exact tokenization analysis and controlled model benchmark."
    )
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--endpoint", default=PROVISIONAL_OLLAMA_ENDPOINT)
    parser.add_argument("--num-ctx", type=int, default=PROVISIONAL_NUM_CTX)
    parser.add_argument("--temperature", type=float, default=PROVISIONAL_TEMPERATURE)
    parser.add_argument("--seed", type=int, default=PROVISIONAL_SEED)
    parser.add_argument("--num-predict", type=int, default=BENCHMARK_NUM_PREDICT)
    parser.add_argument("--repetitions", type=int, default=BENCHMARK_REPETITIONS)
    parser.add_argument(
        "--add-model",
        default=None,
        help="Optional single model tag to evaluate and merge into existing Phase 2 reports.",
    )
    args = parser.parse_args(argv)

    if args.add_model:
        outputs = add_model_to_phase2(
            model_tag=args.add_model,
            base_dir=args.base_dir,
            endpoint=args.endpoint,
            num_ctx=args.num_ctx,
            temperature=args.temperature,
            seed=args.seed,
            num_predict=args.num_predict,
            repetitions=args.repetitions,
        )
    else:
        outputs = run_phase2_pipeline(
            base_dir=args.base_dir,
            endpoint=args.endpoint,
            num_ctx=args.num_ctx,
            temperature=args.temperature,
            seed=args.seed,
            num_predict=args.num_predict,
            repetitions=args.repetitions,
        )
    print(json.dumps(outputs, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
