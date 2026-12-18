"""Offline unit tests for src.chunking.

NOTE: Uses synthetic test text and synthetic BPE tokenizer fixtures (NOT experimental results).
"""

from __future__ import annotations

from src.chunking import (
    chunk_document,
    compute_chunking_statistics,
    verify_chunk_coverage,
)
from tests.test_tokenizer import _make_synthetic_bpe_tokenizer

SYNTHETIC_NOVEL = (
    "PART I\r\n\r\n"
    "Book I. The History Of A Family\r\n\r\n"
    "Chapter I.\r\nFyodor Pavlovitch\r\n\r\n"
    "hello world wrapped line one\r\n"
    "still inside paragraph one.\r\n\r\n"
    "hello world paragraph two with unicode Adelaïda—Miüsov’s “quote”.\r\n\r\n"
    "Chapter II.\r\nSecond Chapter\r\n\r\n"
    "hello world chapter two paragraph one.\r\n\r\n"
    "EPILOGUE\r\n\r\n"
    "Chapter I.\r\nClosing\r\n\r\n"
    "hello world epilogue text."
)


def test_deterministic_chunking_and_complete_zero_overlap_coverage() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    c1 = chunk_document(SYNTHETIC_NOVEL, tokenizer=tok, chunk_token_budget=180, overlap_tokens=0)
    c2 = chunk_document(SYNTHETIC_NOVEL, tokenizer=tok, chunk_token_budget=180, overlap_tokens=0)

    assert c1 == c2
    assert len(c1) >= 3  # Chapter I, Chapter II, Epilogue split cleanly
    cov = verify_chunk_coverage(SYNTHETIC_NOVEL, c1, overlap_tokens=0)
    assert cov["passed"] is True
    assert cov["exact_reconstruction"] is True
    assert "".join(ch.text for ch in c1) == SYNTHETIC_NOVEL

    # Verify structural heading recognition
    assert c1[0].part == "PART I"
    assert c1[0].book == "Book I. The History Of A Family"
    assert c1[0].chapter == "Chapter I. — Fyodor Pavlovitch"
    assert any(ch.part == "EPILOGUE" for ch in c1)


def test_gutenberg_line_wrapping_keeps_paragraph_together() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    wrapped = "hello world line one\r\nhello world line two\r\nhello world line three."
    chunks = chunk_document(wrapped, tokenizer=tok, chunk_token_budget=200, overlap_tokens=0)
    assert len(chunks) == 1
    assert chunks[0].text == wrapped


def test_oversized_paragraph_splits_by_sentences_and_oversized_sentence_by_tokens() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    # Oversized paragraph with 4 distinct sentences
    para = (
        "hello world sentence one. "
        "hello world sentence two. "
        "hello world sentence three. "
        "hello world sentence four."
    )
    chunks = chunk_document(para, tokenizer=tok, chunk_token_budget=30, overlap_tokens=0)
    assert len(chunks) >= 2
    assert all(c.token_count <= 30 for c in chunks)
    assert any("sentence" in c.split_fallback_used for c in chunks)
    assert verify_chunk_coverage(para, chunks, overlap_tokens=0)["exact_reconstruction"] is True

    # Single oversized sentence without punctuation -> must fall back to token_slice
    giant_sentence = "hello world " * 40
    tok_chunks = chunk_document(giant_sentence, tokenizer=tok, chunk_token_budget=20, overlap_tokens=0)
    assert len(tok_chunks) >= 3
    assert all(c.token_count <= 20 for c in tok_chunks)
    assert any("token_slice" in c.split_fallback_used for c in tok_chunks)
    assert verify_chunk_coverage(giant_sentence, tok_chunks, overlap_tokens=0)["exact_reconstruction"] is True


def test_overlapping_chunks_cover_entire_source_and_record_overlap() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    text = "\n\n".join(f"hello world paragraph number {i}." for i in range(1, 9))
    chunks = chunk_document(text, tokenizer=tok, chunk_token_budget=80, overlap_tokens=30)
    assert len(chunks) >= 2
    assert all(c.token_count <= 80 for c in chunks)
    assert chunks[0].overlap_with_previous_tokens == 0
    assert any(c.overlap_with_previous_tokens > 0 for c in chunks[1:])
    cov = verify_chunk_coverage(text, chunks, overlap_tokens=30)
    assert cov["passed"] is True


def test_chunking_statistics_reports_boundaries_and_coverage() -> None:
    tok = _make_synthetic_bpe_tokenizer()
    chunks = chunk_document(SYNTHETIC_NOVEL, tokenizer=tok, chunk_token_budget=100, overlap_tokens=0)
    stats = compute_chunking_statistics(
        SYNTHETIC_NOVEL,
        chunks,
        source_token_count=tok.count_tokens(SYNTHETIC_NOVEL),
        chunk_token_budget=100,
        overlap_tokens=0,
    )
    assert stats["chunk_count"] == len(chunks)
    assert stats["chunks_exceeding_raw_budget"] == []
    assert stats["coverage_verification"]["passed"] is True
    assert "document_end" in stats["end_boundary_counts"]
