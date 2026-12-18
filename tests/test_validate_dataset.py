"""Offline unit tests for src.validate_dataset.

NOTE: All fixtures created in this test module are SYNTHETIC TEST DATA used
solely for unit testing software behavior, never experimental results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.config import DatasetRegistry, EvaluationReferencePaths, GenerationInputPaths
from src.validate_dataset import (
    compute_sha256,
    detect_unwanted_clean_artifacts,
    inspect_reference_summary,
    validate_dataset,
    verify_clean_against_raw,
    verify_pilot_against_clean,
)

# SYNTHETIC TEST DATA - NOT EXPERIMENTAL RESULTS
SYNTHETIC_BOOK1 = """Book I. The History Of A Family


Chapter I.
Fyodor Pavlovitch Karamazov

Synthetic test paragraph for chapter one.


Chapter II.
He Gets Rid Of His Eldest Son

Synthetic test paragraph for chapter two.


Chapter III.
The Second Marriage And The Second Family

Synthetic test paragraph for chapter three.


Chapter IV.
The Third Son, Alyosha

Synthetic test paragraph for chapter four.


Chapter V.
Elders

Synthetic test paragraph for chapter five."""

SYNTHETIC_CLEAN = f"""PART I


{SYNTHETIC_BOOK1}


Book II. An Unfortunate Gathering


Chapter I.
They Arrive At The Monastery

Synthetic test text for book two.

THE END"""

SYNTHETIC_RAW = f"""The Project Gutenberg eBook of Synthetic Novel

*** START OF THE PROJECT GUTENBERG EBOOK SYNTHETIC ***

CONTENTS
PART I
Book I. The History Of A Family

{SYNTHETIC_CLEAN}

*** END OF THE PROJECT GUTENBERG EBOOK SYNTHETIC ***
FULL PROJECT GUTENBERG LICENSE
"""

SYNTHETIC_FULL_REF = (
    "Synthetic full-book summary paragraph one.\n\n"
    "Synthetic full-book summary paragraph two."
)

SYNTHETIC_BOOK1_REF = (
    "Summary—Chapter 1: Intro\nSynthetic summary 1.\n\n"
    "Summary—Chapter 2: Second\nSynthetic summary 2.\n\n"
    "Summary—Chapter 3: Third\nSynthetic summary 3.\n\n"
    "Summary—Chapter 4: Fourth\nSynthetic summary 4.\n\n"
    "Summary—Chapter 5: Fifth\nSynthetic summary 5."
)


def _write_synthetic_dataset(base: Path) -> DatasetRegistry:
    raw_path = base / "data/raw/raw.txt"
    clean_path = base / "data/documents/clean.txt"
    pilot_path = base / "data/documents/book1.txt"
    full_ref_path = base / "data/references/full_ref.txt"
    book1_ref_path = base / "data/references/book1_ref.txt"

    for p, content in [
        (raw_path, SYNTHETIC_RAW),
        (clean_path, SYNTHETIC_CLEAN),
        (pilot_path, SYNTHETIC_BOOK1),
        (full_ref_path, SYNTHETIC_FULL_REF),
        (book1_ref_path, SYNTHETIC_BOOK1_REF),
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    return DatasetRegistry(
        generation_inputs=GenerationInputPaths(
            raw_full_book=raw_path,
            clean_full_book=clean_path,
            pilot_book1=pilot_path,
        ),
        evaluation_references=EvaluationReferencePaths(
            full_book_summary=full_ref_path,
            pilot_book1_summary=book1_ref_path,
        ),
    )


def test_compute_sha256_is_deterministic(tmp_path: Path) -> None:
    sample = tmp_path / "synthetic.txt"
    payload = b"synthetic deterministic hashing fixture\n"
    sample.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert compute_sha256(sample) == expected
    assert compute_sha256(sample) == expected


def test_validate_synthetic_dataset_passes_and_serializes_json(tmp_path: Path) -> None:
    registry = _write_synthetic_dataset(tmp_path)
    report = validate_dataset(registry)

    assert report["overall_passed"] is True
    assert report["all_expected_files_readable"] is True
    assert report["checks"]["clean_vs_raw_alignment"]["exact_contiguous_match"] is True
    assert report["checks"]["clean_unwanted_artifacts"]["passed"] is True
    assert report["checks"]["pilot_vs_clean_alignment"]["all_five_chapters_present"] is True
    assert report["checks"]["pilot_vs_clean_alignment"]["chapters_in_strict_order"] is True
    assert report["checks"]["full_book_reference_structure"]["passed"] is True
    assert report["checks"]["pilot_book1_reference_structure"]["passed"] is True

    # Ensure JSON serialization and epistemic scope fields
    dumped = json.dumps(report)
    reloaded = json.loads(dumped)
    assert "verification_scope" in reloaded
    assert "unverified_properties" in reloaded["verification_scope"]
    assert "NOT model token counts" in reloaded["tokenization_notice"]


def test_boundary_whitespace_difference_is_explicitly_documented() -> None:
    clean_with_ws = "\n\n" + SYNTHETIC_CLEAN + "\n  \n"
    result = verify_clean_against_raw(SYNTHETIC_RAW, clean_with_ws)
    assert result["passed"] is True
    assert result["exact_contiguous_match"] is False
    assert result["contiguous_match_allowing_boundary_whitespace"] is True
    assert result["clean_leading_whitespace_chars"] == 2
    assert result["clean_trailing_whitespace_chars"] == 4


def test_modified_clean_interior_fails_contiguous_check() -> None:
    altered_clean = SYNTHETIC_CLEAN.replace("chapter two.", "chapter TWO altered.")
    result = verify_clean_against_raw(SYNTHETIC_RAW, altered_clean)
    assert result["passed"] is False
    assert result["exact_contiguous_match"] is False
    assert result["contiguous_match_allowing_boundary_whitespace"] is False


def test_unwanted_artifacts_detected_in_clean_text() -> None:
    contaminated = (
        SYNTHETIC_CLEAN
        + "\nCONTENTS\nFOOTNOTES:\n[1] Footnote text.\nProject Gutenberg License\n"
    )
    result = detect_unwanted_clean_artifacts(contaminated)
    assert result["passed"] is False
    assert result["categories"]["gutenberg_metadata"]["count"] >= 1
    assert result["categories"]["table_of_contents"]["count"] >= 1
    assert result["categories"]["footnote_sections"]["count"] >= 1
    assert result["categories"]["license_section"]["count"] >= 1
    assert result["warnings"]["inline_footnote_markers"]["count"] >= 1


def test_inline_footnote_markers_are_warnings_not_failures() -> None:
    with_inline = SYNTHETIC_CLEAN.replace("chapter one.", "chapter one.[1]")
    result = detect_unwanted_clean_artifacts(with_inline)
    assert result["passed"] is True
    assert result["total_artifact_matches"] == 0
    assert result["total_warning_matches"] == 1
    assert result["warnings"]["inline_footnote_markers"]["count"] == 1


def test_pilot_missing_or_out_of_order_chapter_fails() -> None:
    missing_ch3 = SYNTHETIC_BOOK1.replace("Chapter III.", "Section Three.")
    res_missing = verify_pilot_against_clean(SYNTHETIC_CLEAN, missing_ch3)
    assert res_missing["passed"] is False
    assert res_missing["all_five_chapters_present"] is False

    swapped = (
        "Book I. The History Of A Family\n"
        "Chapter I.\nA\nChapter II.\nB\nChapter IV.\nD\nChapter III.\nC\nChapter V.\nE"
    )
    res_swapped = verify_pilot_against_clean(swapped + "\n\nBook II. Next", swapped)
    assert res_swapped["passed"] is False
    assert res_swapped["all_five_chapters_present"] is True
    assert res_swapped["chapters_in_strict_order"] is False


def test_missing_file_and_case_mismatch_reported_explicitly(tmp_path: Path) -> None:
    registry = _write_synthetic_dataset(tmp_path)
    # Ask for a capitalized filename that does not exist on case-sensitive Linux
    mismatched_registry = DatasetRegistry(
        generation_inputs=registry.generation_inputs,
        evaluation_references=EvaluationReferencePaths(
            full_book_summary=tmp_path / "data/references/Full_ref.txt",
            pilot_book1_summary=registry.evaluation_references.pilot_book1_summary,
        ),
    )
    report = validate_dataset(mismatched_registry)
    assert report["overall_passed"] is False
    assert "full_book_reference" in report["missing_or_unreadable_roles"]
    ref_record = report["files"]["full_book_reference"]
    assert ref_record["exists"] is False
    assert ref_record["expected_path"].endswith("Full_ref.txt")
    assert any(p.endswith("full_ref.txt") for p in ref_record.get("case_insensitive_matches", []))


def test_malformed_non_utf8_file_handled_explicitly(tmp_path: Path) -> None:
    registry = _write_synthetic_dataset(tmp_path)
    registry.generation_inputs.clean_full_book.write_bytes(b"\xff\xfe\x80\x81invalid-utf8")

    report = validate_dataset(registry)
    assert report["overall_passed"] is False
    clean_record = report["files"]["clean_full_book"]
    assert clean_record["exists"] is True
    assert clean_record["readable_utf8"] is False
    assert clean_record["sha256"] is not None
    assert "UTF-8" in (clean_record["error"] or "")
    assert report["checks"]["clean_vs_raw_alignment"]["skipped"] is True


def test_reference_inspection_detects_empty_and_html_content() -> None:
    empty_res = inspect_reference_summary("   \n\n  ", role="synthetic_empty")
    assert empty_res["passed"] is False
    assert empty_res["is_non_empty"] is False

    html_res = inspect_reference_summary("<html><body>404 Not Found</body></html>", role="synthetic_html")
    assert html_res["passed"] is False
    assert "html_markup" in html_res["structural_anomalies"]
    assert "http_error_text" in html_res["structural_anomalies"]
