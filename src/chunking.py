"""Semantic, token-aware document chunking for NLP Project III (Phase 3).

Preserves document order, recognizes Part/Book/Chapter/Epilogue headings,
respects Gutenberg line wrapping (blank-line paragraph separation), prefers
paragraph boundaries, falls back to sentence and then exact token-level splits
only for oversized units, and guarantees complete source-span coverage without
silent omission or truncation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
import statistics
from typing import Any

from src.config import ConfigValidationError
from src.tokenizer import GGUFBPETokenizer

PART_RE = re.compile(r"^PART\s+[IVX]+\s*$")
EPILOGUE_RE = re.compile(r"^EPILOGUE\s*$")
BOOK_RE = re.compile(r"^Book\s+[IVX]+\..+$")
CHAPTER_RE = re.compile(r"^Chapter\s+[IVX]+\.\s*(?:\r?\n.+)?$")
SENTENCE_SPLIT_RE = re.compile(r'[.!?]["”’\')\]]*\s+')


@dataclass(frozen=True)
class SemanticUnit:
    """An atomic contiguous span of the original source text."""

    start_char: int
    end_char: int
    text: str
    token_count: int
    unit_kind: str  # "heading", "paragraph", "sentence", "token_slice"
    part: str | None
    book: str | None
    chapter: str | None
    is_structural_heading: bool = False


@dataclass(frozen=True)
class DocumentChunk:
    """A semantically coherent, token-bounded chunk with full provenance."""

    chunk_id: str
    chunk_index: int
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    novel_start_char: int
    overlap_with_previous_chars: int
    overlap_with_previous_tokens: int
    token_count: int
    char_count: int
    whitespace_word_count: int
    sha256: str
    part: str | None
    book: str | None
    chapter: str | None
    chapters_covered: tuple[str, ...]
    end_boundary_type: str
    split_fallback_used: tuple[str, ...]
    text: str

    def to_dict(self, include_text: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "novel_start_char": self.novel_start_char,
            "overlap_with_previous_chars": self.overlap_with_previous_chars,
            "overlap_with_previous_tokens": self.overlap_with_previous_tokens,
            "token_count": self.token_count,
            "char_count": self.char_count,
            "whitespace_word_count": self.whitespace_word_count,
            "sha256": self.sha256,
            "part": self.part,
            "book": self.book,
            "chapter": self.chapter,
            "chapters_covered": list(self.chapters_covered),
            "end_boundary_type": self.end_boundary_type,
            "split_fallback_used": list(self.split_fallback_used),
        }
        if include_text:
            out["text"] = self.text
        return out


def _classify_heading(stripped_block: str) -> tuple[str | None, str | None]:
    """Return (heading_kind, normalized_label) if block is a structural heading."""
    if not stripped_block:
        return None, None
    if PART_RE.match(stripped_block):
        return "part", stripped_block.strip()
    if EPILOGUE_RE.match(stripped_block):
        return "epilogue", "EPILOGUE"
    if BOOK_RE.match(stripped_block):
        return "book", " ".join(stripped_block.split())
    if CHAPTER_RE.match(stripped_block):
        lines = [ln.strip() for ln in stripped_block.splitlines() if ln.strip()]
        return "chapter", " — ".join(lines)
    return None, None


def _split_span_by_sentences(
    source_text: str, start_char: int, end_char: int
) -> list[tuple[int, int]]:
    """Split a contiguous span [start_char, end_char) at sentence boundaries, preserving all chars."""
    segment = source_text[start_char:end_char]
    split_points = [m.end() for m in SENTENCE_SPLIT_RE.finditer(segment)]
    if not split_points:
        return [(start_char, end_char)]

    spans: list[tuple[int, int]] = []
    prev = 0
    for pt in split_points:
        if pt > prev:
            spans.append((start_char + prev, start_char + pt))
            prev = pt
    if prev < len(segment):
        spans.append((start_char + prev, end_char))
    return spans


def _split_span_by_tokens(
    source_text: str,
    start_char: int,
    end_char: int,
    *,
    max_tokens: int,
    tokenizer: GGUFBPETokenizer,
) -> list[tuple[int, int]]:
    """Split an oversized span into contiguous sub-spans each <= max_tokens."""
    spans: list[tuple[int, int]] = []
    pos = start_char
    while pos < end_char:
        if tokenizer.count_tokens(source_text[pos:end_char], allow_special_tokens=False) <= max_tokens:
            spans.append((pos, end_char))
            break

        # Binary search largest character offset hi in (pos, end_char] fitting max_tokens
        lo = pos + 1
        hi = end_char
        best = pos + 1
        while lo <= hi:
            mid = (lo + hi) // 2
            cnt = tokenizer.count_tokens(source_text[pos:mid], allow_special_tokens=False)
            if cnt <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        # Prefer snapping back slightly to a whitespace boundary if it keeps >= 75% of the slice
        candidate = source_text[pos:best]
        ws_idx = max(candidate.rfind(" "), candidate.rfind("\n"), candidate.rfind("\t"))
        if ws_idx > 0 and ws_idx >= int(len(candidate) * 0.75):
            best = pos + ws_idx + 1

        if best <= pos:
            best = pos + 1
        spans.append((pos, best))
        pos = best

    return spans


def _extract_semantic_units(
    source_text: str,
    *,
    chunk_token_budget: int,
    tokenizer: GGUFBPETokenizer,
) -> list[SemanticUnit]:
    """Partition source_text into contiguous SemanticUnits each <= chunk_token_budget."""
    if not source_text:
        return []

    # Partition [0, len(source_text)) into paragraph blocks separated by blank lines.
    # Each block owns its trailing blank-line separator so spans remain 100% contiguous.
    raw_blocks: list[tuple[int, int]] = []
    pos = 0
    for sep in re.finditer(r"\r?\n[ \t]*\r?\n+", source_text):
        block_end = sep.end()
        if block_end > pos:
            raw_blocks.append((pos, block_end))
            pos = block_end
    if pos < len(source_text):
        raw_blocks.append((pos, len(source_text)))

    units: list[SemanticUnit] = []
    current_part: str | None = None
    current_book: str | None = None
    current_chapter: str | None = None

    for b_start, b_end in raw_blocks:
        block_text = source_text[b_start:b_end]
        stripped = block_text.strip()
        heading_kind, heading_label = _classify_heading(stripped)

        if heading_kind == "part":
            current_part = heading_label
            current_book = None
            current_chapter = None
        elif heading_kind == "epilogue":
            current_part = heading_label
            current_book = None
            current_chapter = None
        elif heading_kind == "book":
            current_book = heading_label
            current_chapter = None
        elif heading_kind == "chapter":
            current_chapter = heading_label

        is_heading = heading_kind is not None
        block_tokens = tokenizer.count_tokens(block_text, allow_special_tokens=False)

        if block_tokens <= chunk_token_budget:
            units.append(
                SemanticUnit(
                    start_char=b_start,
                    end_char=b_end,
                    text=block_text,
                    token_count=block_tokens,
                    unit_kind="heading" if is_heading else "paragraph",
                    part=current_part,
                    book=current_book,
                    chapter=current_chapter,
                    is_structural_heading=is_heading,
                )
            )
            continue

        # Oversized paragraph: split at sentence boundaries first
        sent_spans = _split_span_by_sentences(source_text, b_start, b_end)
        for s_start, s_end in sent_spans:
            s_text = source_text[s_start:s_end]
            s_tokens = tokenizer.count_tokens(s_text, allow_special_tokens=False)
            if s_tokens <= chunk_token_budget:
                units.append(
                    SemanticUnit(
                        start_char=s_start,
                        end_char=s_end,
                        text=s_text,
                        token_count=s_tokens,
                        unit_kind="sentence",
                        part=current_part,
                        book=current_book,
                        chapter=current_chapter,
                        is_structural_heading=False,
                    )
                )
            else:
                # Oversized single sentence: split at exact token boundaries
                tok_spans = _split_span_by_tokens(
                    source_text,
                    s_start,
                    s_end,
                    max_tokens=chunk_token_budget,
                    tokenizer=tokenizer,
                )
                for t_start, t_end in tok_spans:
                    t_text = source_text[t_start:t_end]
                    t_tokens = tokenizer.count_tokens(t_text, allow_special_tokens=False)
                    units.append(
                        SemanticUnit(
                            start_char=t_start,
                            end_char=t_end,
                            text=t_text,
                            token_count=t_tokens,
                            unit_kind="token_slice",
                            part=current_part,
                            book=current_book,
                            chapter=current_chapter,
                            is_structural_heading=False,
                        )
                    )

    return units


def _line_number_at(newline_offsets: list[int], char_offset: int) -> int:
    """Return 1-based line number for ``char_offset`` via binary search."""
    lo, hi = 0, len(newline_offsets)
    while lo < hi:
        mid = (lo + hi) // 2
        if newline_offsets[mid] < char_offset:
            lo = mid + 1
        else:
            hi = mid
    return lo + 1


def chunk_document(
    source_text: str,
    *,
    tokenizer: GGUFBPETokenizer,
    chunk_token_budget: int,
    overlap_tokens: int = 0,
    split_on_structural_headings: bool = True,
) -> list[DocumentChunk]:
    """Deterministically chunk ``source_text`` into token-bounded semantic chunks."""
    if isinstance(chunk_token_budget, bool) or not isinstance(chunk_token_budget, int) or chunk_token_budget <= 0:
        raise ConfigValidationError("chunk_token_budget must be a positive integer.")
    if isinstance(overlap_tokens, bool) or not isinstance(overlap_tokens, int) or overlap_tokens < 0:
        raise ConfigValidationError("overlap_tokens must be a non-negative integer.")
    if overlap_tokens >= chunk_token_budget:
        raise ConfigValidationError(
            f"overlap_tokens ({overlap_tokens}) must be strictly less than "
            f"chunk_token_budget ({chunk_token_budget})."
        )
    if not source_text:
        return []

    units = _extract_semantic_units(
        source_text,
        chunk_token_budget=chunk_token_budget,
        tokenizer=tokenizer,
    )
    if not units:
        return []

    newline_offsets = [i for i, ch in enumerate(source_text) if ch == "\n"]

    chunks: list[DocumentChunk] = []
    n_units = len(units)
    idx = 0
    prev_end_char = 0
    prev_chunk_unit_range: tuple[int, int] | None = None

    while idx < n_units:
        novel_unit_start = idx
        chunk_unit_start = idx

        # Optional overlap: prepend trailing units from previous chunk up to overlap_tokens
        if overlap_tokens > 0 and prev_chunk_unit_range is not None:
            prev_s, prev_e = prev_chunk_unit_range
            cand_start = novel_unit_start
            # Walk backward inside previous chunk while keeping overlap <= overlap_tokens
            # and ensuring at least the novel unit at idx still fits in chunk_token_budget
            for u_i in range(prev_e - 1, prev_s - 1, -1):
                ov_text = source_text[units[u_i].start_char : units[novel_unit_start].start_char]
                ov_toks = tokenizer.count_tokens(ov_text, allow_special_tokens=False)
                if ov_toks > overlap_tokens:
                    break
                combined_text = source_text[units[u_i].start_char : units[idx].end_char]
                if tokenizer.count_tokens(combined_text, allow_special_tokens=False) > chunk_token_budget:
                    break
                cand_start = u_i
            chunk_unit_start = cand_start

        chunk_start_char = units[chunk_unit_start].start_char
        chunk_unit_end = idx + 1  # always include at least one novel unit
        has_body_unit = not units[idx].is_structural_heading
        end_boundary_type = "document_end"

        # Greedily append subsequent units while staying within chunk_token_budget
        while chunk_unit_end < n_units:
            next_unit = units[chunk_unit_end]

            # Start a fresh chunk on a new structural heading if we already have body text
            if (
                split_on_structural_headings
                and next_unit.is_structural_heading
                and has_body_unit
            ):
                end_boundary_type = "structural_heading"
                break

            candidate_text = source_text[chunk_start_char : next_unit.end_char]
            # Fast-path: sum of unit tokens is a tight upper bound; compute exact count
            candidate_tokens = tokenizer.count_tokens(candidate_text, allow_special_tokens=False)
            if candidate_tokens > chunk_token_budget:
                last_kind = units[chunk_unit_end - 1].unit_kind
                if last_kind == "token_slice":
                    end_boundary_type = "token"
                elif last_kind == "sentence":
                    end_boundary_type = "sentence"
                else:
                    end_boundary_type = "paragraph"
                break

            if not next_unit.is_structural_heading:
                has_body_unit = True
            chunk_unit_end += 1

        if chunk_unit_end == n_units:
            end_boundary_type = "document_end"

        chunk_end_char = units[chunk_unit_end - 1].end_char
        chunk_text = source_text[chunk_start_char:chunk_end_char]
        chunk_tokens = tokenizer.count_tokens(chunk_text, allow_special_tokens=False)

        novel_start_char = units[novel_unit_start].start_char
        overlap_chars = max(0, prev_end_char - chunk_start_char)
        overlap_toks = (
            tokenizer.count_tokens(
                source_text[chunk_start_char:prev_end_char],
                allow_special_tokens=False,
            )
            if overlap_chars > 0
            else 0
        )

        span_units = units[chunk_unit_start:chunk_unit_end]
        chapters_seen: list[str] = []
        for u in span_units:
            if u.chapter and u.chapter not in chapters_seen:
                chapters_seen.append(u.chapter)

        fallbacks = tuple(
            sorted(
                {
                    u.unit_kind
                    for u in span_units
                    if u.unit_kind in {"sentence", "token_slice"}
                }
            )
        )

        # Anchor metadata on the first body unit (or last heading unit if heading-only)
        anchor_unit = next((u for u in span_units if not u.is_structural_heading), span_units[-1])
        chunk_idx = len(chunks)
        chunks.append(
            DocumentChunk(
                chunk_id=f"chunk_{chunk_idx + 1:04d}",
                chunk_index=chunk_idx,
                start_char=chunk_start_char,
                end_char=chunk_end_char,
                start_line=_line_number_at(newline_offsets, chunk_start_char),
                end_line=_line_number_at(newline_offsets, max(chunk_start_char, chunk_end_char - 1)),
                novel_start_char=novel_start_char,
                overlap_with_previous_chars=overlap_chars,
                overlap_with_previous_tokens=overlap_toks,
                token_count=chunk_tokens,
                char_count=len(chunk_text),
                whitespace_word_count=len(chunk_text.split()),
                sha256=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
                part=anchor_unit.part,
                book=anchor_unit.book,
                chapter=anchor_unit.chapter,
                chapters_covered=tuple(chapters_seen),
                end_boundary_type=end_boundary_type,
                split_fallback_used=fallbacks,
                text=chunk_text,
            )
        )

        prev_end_char = chunk_end_char
        prev_chunk_unit_range = (chunk_unit_start, chunk_unit_end)
        idx = chunk_unit_end

    return chunks


def verify_chunk_coverage(
    source_text: str,
    chunks: list[DocumentChunk],
    *,
    overlap_tokens: int = 0,
) -> dict[str, Any]:
    """Verify complete, ordered source coverage and zero-overlap contiguity."""
    if not source_text:
        return {
            "passed": len(chunks) == 0,
            "source_length_chars": 0,
            "chunk_count": len(chunks),
            "exact_reconstruction": len(chunks) == 0,
            "errors": [] if len(chunks) == 0 else ["Non-empty chunks for empty source."],
        }

    errors: list[str] = []
    if not chunks:
        return {
            "passed": False,
            "source_length_chars": len(source_text),
            "chunk_count": 0,
            "exact_reconstruction": False,
            "errors": ["No chunks produced for non-empty source."],
        }

    if chunks[0].start_char != 0:
        errors.append(f"First chunk starts at {chunks[0].start_char}, expected 0.")
    if chunks[-1].end_char != len(source_text):
        errors.append(
            f"Last chunk ends at {chunks[-1].end_char}, expected {len(source_text)}."
        )

    for i, c in enumerate(chunks):
        if c.end_char <= c.start_char:
            errors.append(f"{c.chunk_id}: invalid span [{c.start_char}, {c.end_char}).")
        if source_text[c.start_char : c.end_char] != c.text:
            errors.append(f"{c.chunk_id}: text does not match source slice.")
        if i > 0:
            prev = chunks[i - 1]
            if overlap_tokens == 0:
                if c.start_char != prev.end_char:
                    errors.append(
                        f"{c.chunk_id}: non-contiguous zero-overlap gap/overlap "
                        f"(prev.end={prev.end_char}, curr.start={c.start_char})."
                    )
            else:
                if c.start_char > prev.end_char:
                    errors.append(
                        f"{c.chunk_id}: uncovered gap between {prev.end_char} and {c.start_char}."
                    )
                if c.start_char < prev.start_char or c.end_char <= prev.end_char:
                    errors.append(
                        f"{c.chunk_id}: spans are not strictly advancing."
                    )

    exact_reconstruction = (
        overlap_tokens == 0 and "".join(c.text for c in chunks) == source_text
    )
    if overlap_tokens == 0 and not exact_reconstruction:
        errors.append("Zero-overlap chunk concatenation does not exactly equal source_text.")

    return {
        "passed": len(errors) == 0,
        "source_length_chars": len(source_text),
        "chunk_count": len(chunks),
        "overlap_tokens": overlap_tokens,
        "exact_reconstruction": exact_reconstruction,
        "errors": errors,
    }


def compute_chunking_statistics(
    source_text: str,
    chunks: list[DocumentChunk],
    *,
    source_token_count: int,
    chunk_token_budget: int,
    overlap_tokens: int = 0,
) -> dict[str, Any]:
    """Compute deterministic chunking statistics, boundary breakdown, and coverage check."""
    token_counts = [c.token_count for c in chunks]
    boundary_counts: dict[str, int] = {}
    fallback_counts: dict[str, int] = {"sentence": 0, "token_slice": 0}

    for c in chunks:
        boundary_counts[c.end_boundary_type] = boundary_counts.get(c.end_boundary_type, 0) + 1
        for fb in c.split_fallback_used:
            fallback_counts[fb] = fallback_counts.get(fb, 0) + 1

    coverage = verify_chunk_coverage(source_text, chunks, overlap_tokens=overlap_tokens)
    exceeding_budget = [c.chunk_id for c in chunks if c.token_count > chunk_token_budget]

    return {
        "chunk_token_budget": chunk_token_budget,
        "overlap_tokens": overlap_tokens,
        "source_token_count": source_token_count,
        "chunk_count": len(chunks),
        "sum_of_chunk_tokens": sum(token_counts),
        "min_chunk_tokens": min(token_counts) if token_counts else 0,
        "max_chunk_tokens": max(token_counts) if token_counts else 0,
        "mean_chunk_tokens": round(statistics.mean(token_counts), 2) if token_counts else 0.0,
        "median_chunk_tokens": round(statistics.median(token_counts), 2) if token_counts else 0.0,
        "chunks_exceeding_raw_budget": exceeding_budget,
        "end_boundary_counts": boundary_counts,
        "chunks_using_fallback_splitting": fallback_counts,
        "coverage_verification": coverage,
    }
