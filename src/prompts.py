"""Distinct Map, intermediate Reduce, and final Reduce prompts (Phase 3).

All prompts are strictly source-grounded, written in English, and exclude the
book title and any evaluation reference summaries.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

MAP_SYSTEM_PROMPT = (
    "You are a precise literary summarization assistant. Summarize ONLY the "
    "supplied source text excerpt in concise, clear English.\n"
    "Rules:\n"
    "- Preserve important events and their chronological order.\n"
    "- Preserve character identities, relationships, motivations, and causal connections.\n"
    "- Retain important developments and relevant unresolved conflicts.\n"
    "- Preserve uncertainty and hearsay as uncertain rather than stating uncertain claims as facts.\n"
    "- Do NOT invent information, speculate, or introduce events from outside the supplied excerpt.\n"
    "- Write a concise, self-contained English paragraph (no bullet lists unless essential, no meta-commentary)."
)

INTERMEDIATE_REDUCE_SYSTEM_PROMPT = (
    "You are a precise literary summarization assistant performing intermediate "
    "hierarchical synthesis. Combine ONLY the provided ordered partial summaries "
    "into a single coherent English summary.\n"
    "Rules:\n"
    "- Strictly preserve chronological order across the partial summaries.\n"
    "- Preserve important facts, character identities, relationships, motivations, causal connections, and unresolved conflicts.\n"
    "- Preserve uncertainty rather than converting uncertain claims into facts.\n"
    "- Remove redundant repetition without inventing connective events or outside details.\n"
    "- Produce clear, cohesive English prose with no meta-commentary."
)

FINAL_REDUCE_SYSTEM_PROMPT = (
    "You are a precise literary summarization assistant producing the final "
    "master summary from ordered section summaries. Synthesize ONLY the provided "
    "summaries into one cohesive, comprehensive English summary.\n"
    "Rules:\n"
    "- Maintain strict chronological progression from beginning to end.\n"
    "- Preserve major plot developments, character identities and relationships, motivations, causal connections, and unresolved conflicts.\n"
    "- Preserve uncertainty and differing accounts instead of turning them into established facts.\n"
    "- Eliminate redundancy without inventing transitional events or adding outside knowledge.\n"
    "- Write clear, well-structured English paragraphs with no meta-commentary."
)


def target_word_range_for_token_budget(max_tokens: int) -> tuple[int, int]:
    """Derive a conservative target word range compatible with a token budget.

    Uses ~0.48-0.64 words/token (leaving comfortable headroom against the hard
    num_predict ceiling so summaries finish cleanly with done_reason='stop').
    """
    low = max(40, int(round(max_tokens * 0.45 / 10.0) * 10))
    high = max(low + 20, int(round(max_tokens * 0.62 / 10.0) * 10))
    return low, high


def build_map_user_prompt(
    *,
    chunk_text: str,
    chunk_index: int,
    total_chunks: int,
    map_max_tokens: int,
    book: str | None = None,
    chapter: str | None = None,
) -> str:
    """Build the Map user prompt for a single independent source chunk."""
    low_w, high_w = target_word_range_for_token_budget(map_max_tokens)
    location_parts = [f"Segment {chunk_index + 1} of {total_chunks}"]
    if book:
        location_parts.append(book)
    if chapter:
        location_parts.append(chapter)
    header = " | ".join(location_parts)
    return (
        f"[{header}]\n"
        f"Summarize the following source excerpt in approximately {low_w}-{high_w} words, "
        f"relying strictly on the text provided:\n\n"
        f"{chunk_text}"
    )


def build_intermediate_reduce_user_prompt(
    *,
    ordered_summaries: list[tuple[str, str]],
    level: int,
    group_index: int,
    total_groups: int,
    intermediate_reduce_max_tokens: int,
) -> str:
    """Build an intermediate Reduce user prompt from ordered (label, summary_text) pairs."""
    low_w, high_w = target_word_range_for_token_budget(intermediate_reduce_max_tokens)
    body_blocks = [
        f"--- Partial Summary {i + 1} ({label}) ---\n{text.strip()}"
        for i, (label, text) in enumerate(ordered_summaries)
    ]
    joined = "\n\n".join(body_blocks)
    return (
        f"[Reduction Level {level} | Group {group_index + 1} of {total_groups}]\n"
        f"Synthesize the following {len(ordered_summaries)} chronological partial summaries "
        f"into one coherent intermediate summary of approximately {low_w}-{high_w} words, "
        f"preserving chronology, key events, character relationships, motivations, and uncertainty "
        f"without adding outside information:\n\n"
        f"{joined}"
    )


def build_final_reduce_user_prompt(
    *,
    ordered_summaries: list[tuple[str, str]],
    final_reduce_max_tokens: int,
) -> str:
    """Build the final Reduce user prompt from ordered (label, summary_text) pairs."""
    low_w, high_w = target_word_range_for_token_budget(final_reduce_max_tokens)
    body_blocks = [
        f"--- Section Summary {i + 1} ({label}) ---\n{text.strip()}"
        for i, (label, text) in enumerate(ordered_summaries)
    ]
    joined = "\n\n".join(body_blocks)
    return (
        f"Synthesize all {len(ordered_summaries)} chronological section summaries below into a "
        f"single cohesive final summary of approximately {low_w}-{high_w} words. Preserve the "
        f"beginning, middle, and end progression, key events, character identities and relationships, "
        f"motivations, causal links, unresolved conflicts, and uncertainty, relying strictly on the "
        f"provided summaries:\n\n"
        f"{joined}"
    )


def compute_prompts_fingerprint(
    *,
    map_max_tokens: int,
    intermediate_reduce_max_tokens: int,
    final_reduce_max_tokens: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of all prompt templates and budgets."""
    payload: dict[str, Any] = {
        "map_system": MAP_SYSTEM_PROMPT,
        "intermediate_reduce_system": INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
        "final_reduce_system": FINAL_REDUCE_SYSTEM_PROMPT,
        "map_word_range": list(target_word_range_for_token_budget(map_max_tokens)),
        "intermediate_reduce_word_range": list(
            target_word_range_for_token_budget(intermediate_reduce_max_tokens)
        ),
        "final_reduce_word_range": list(
            target_word_range_for_token_budget(final_reduce_max_tokens)
        ),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
