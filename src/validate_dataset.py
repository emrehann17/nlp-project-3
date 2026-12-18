"""Deterministic dataset integrity validation for NLP Project III (Phase 1).

This script inspects the local dataset files without modifying, rewriting,
paraphrasing, or silently normalizing them. It produces a machine-readable JSON
report distinguishing verified structural checks from unverified semantic
properties.

Note: Whitespace-delimited word counts recorded here are NOT model token counts.
Model-specific tokenization is deferred to Phase 2.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from src.config import DatasetRegistry

PILOT_CHAPTER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Chapter I", re.compile(r"(?m)^Chapter I\.\r?(?:\n[^\r\n]+)?")),
    ("Chapter II", re.compile(r"(?m)^Chapter II\.\r?(?:\n[^\r\n]+)?")),
    ("Chapter III", re.compile(r"(?m)^Chapter III\.\r?(?:\n[^\r\n]+)?")),
    ("Chapter IV", re.compile(r"(?m)^Chapter IV\.\r?(?:\n[^\r\n]+)?")),
    ("Chapter V", re.compile(r"(?m)^Chapter V\.\r?(?:\n[^\r\n]+)?")),
)

UNWANTED_CLEAN_PATTERNS: dict[str, re.Pattern[str]] = {
    "gutenberg_metadata": re.compile(
        r"(?i:project gutenberg|\*\*\*\s*(?:start|end)\s+of|www\.gutenberg\.org|"
        r"gutenberg(?:-tm)?\s+ebook|transcriber'?s note)"
        r"|(?m:^Produced by\b)"
    ),
    "table_of_contents": re.compile(r"(?m)^\s*(?:TABLE OF )?CONTENTS\s*\r?$", re.IGNORECASE),
    "footnote_sections": re.compile(
        r"(?m)(?:^\s*FOOTNOTES?\b|\[Footnote\b)", re.IGNORECASE
    ),
    "license_section": re.compile(
        r"(?i)(full project gutenberg license|project gutenberg license|"
        r"general terms of use and redistributing)"
    ),
}

# Approved Phase 2 policy: legitimate inline footnote markers (e.g., [1]..[9])
# in the untouched Gutenberg body text are recorded as warnings, not failures.
WARNING_CLEAN_PATTERNS: dict[str, re.Pattern[str]] = {
    "inline_footnote_markers": re.compile(r"\[\d+\]"),
}

REFERENCE_ANOMALY_PATTERNS: dict[str, re.Pattern[str]] = {
    "html_markup": re.compile(r"(?i)<(?:!doctype|html|head|body|div|script|style|p)\b"),
    "http_error_text": re.compile(r"(?i)\b(?:404 not found|403 forbidden|access denied|cloudflare)\b"),
    "placeholder_text": re.compile(r"(?i)\b(?:lorem ipsum|todo|tbd|placeholder)\b"),
}


def compute_sha256(path: Path) -> str:
    """Compute the deterministic SHA-256 hex digest of a file's raw bytes."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _find_case_insensitive_matches(path: Path) -> list[str]:
    """Return sibling paths that match ``path.name`` case-insensitively."""
    parent = path.parent
    if not parent.is_dir():
        return []
    target_lower = path.name.lower()
    matches: list[str] = []
    for entry in sorted(parent.iterdir(), key=lambda p: p.name):
        if entry.name.lower() == target_lower and entry.name != path.name:
            matches.append(str(entry))
    return matches


def inspect_text_file(path: Path, role: str) -> tuple[dict[str, Any], str | None]:
    """Verify existence, UTF-8 readability, SHA-256 hash, and text statistics."""
    record: dict[str, Any] = {
        "role": role,
        "expected_path": str(path),
        "exists": False,
        "readable_utf8": False,
        "sha256": None,
        "size_bytes": None,
        "char_count": None,
        "whitespace_word_count": None,
        "line_count": None,
        "has_utf8_bom": None,
        "line_endings": None,
        "error": None,
    }

    if not path.exists():
        record["error"] = f"Expected file not found: {path}"
        near_matches = _find_case_insensitive_matches(path)
        if near_matches:
            record["case_insensitive_matches"] = near_matches
        return record, None

    if not path.is_file():
        record["error"] = f"Expected path is not a regular file: {path}"
        return record, None

    record["exists"] = True
    record["size_bytes"] = path.stat().st_size
    record["sha256"] = compute_sha256(path)

    try:
        raw_bytes = path.read_bytes()
        text = raw_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        record["error"] = f"Failed to read file as UTF-8: {exc}"
        return record, None

    record["readable_utf8"] = True
    record["has_utf8_bom"] = text.startswith("\ufeff")
    crlf_count = text.count("\r\n")
    lf_only_count = text.count("\n") - crlf_count
    if crlf_count > 0 and lf_only_count > 0:
        record["line_endings"] = "mixed"
    elif crlf_count > 0:
        record["line_endings"] = "CRLF"
    elif lf_only_count > 0:
        record["line_endings"] = "LF"
    else:
        record["line_endings"] = "none"

    record["char_count"] = len(text)
    record["whitespace_word_count"] = len(text.split())
    record["line_count"] = len(text.splitlines())
    return record, text


def verify_clean_against_raw(raw_text: str, clean_text: str) -> dict[str, Any]:
    """Verify clean document boundaries and exact contiguous extraction from raw."""
    stripped_clean = clean_text.strip()
    leading_ws_len = len(clean_text) - len(clean_text.lstrip())
    trailing_ws_len = len(clean_text) - len(clean_text.rstrip())

    clean_lines = [line.strip() for line in stripped_clean.splitlines()] if stripped_clean else []
    first_nonempty_line = clean_lines[0] if clean_lines else ""
    last_nonempty_line = clean_lines[-1] if clean_lines else ""

    starts_at_part_i = first_nonempty_line == "PART I"
    ends_at_the_end = last_nonempty_line == "THE END"

    # Check exact contiguous extraction
    exact_idx = raw_text.find(clean_text)
    exact_contiguous = exact_idx != -1

    boundary_ws_only_match = False
    match_start_char: int | None = None
    match_end_char: int | None = None
    match_start_line: int | None = None
    match_end_line: int | None = None
    boundary_whitespace_note: str | None = None

    if exact_contiguous:
        match_start_char = exact_idx
        match_end_char = exact_idx + len(clean_text)
        match_start_line = raw_text[:match_start_char].count("\n") + 1
        match_end_line = raw_text[:match_end_char].count("\n") + 1
        boundary_ws_only_match = True
        boundary_whitespace_note = "Exact byte/character match with zero boundary differences."
    elif stripped_clean:
        stripped_idx = raw_text.find(stripped_clean)
        if stripped_idx != -1:
            boundary_ws_only_match = True
            match_start_char = stripped_idx
            match_end_char = stripped_idx + len(stripped_clean)
            match_start_line = raw_text[:match_start_char].count("\n") + 1
            match_end_line = raw_text[:match_end_char].count("\n") + 1
            boundary_whitespace_note = (
                f"Contiguous match after stripping boundary whitespace "
                f"(leading_whitespace_chars={leading_ws_len}, "
                f"trailing_whitespace_chars={trailing_ws_len})."
            )
        else:
            raw_lf = raw_text.replace("\r\n", "\n")
            clean_lf_stripped = stripped_clean.replace("\r\n", "\n")
            lf_idx = raw_lf.find(clean_lf_stripped)
            if lf_idx != -1:
                boundary_ws_only_match = False
                boundary_whitespace_note = (
                    "Content matches only after CRLF/LF line-ending normalization "
                    "(not an exact raw substring)."
                )
            else:
                boundary_whitespace_note = (
                    "Clean document is NOT a contiguous extraction of the raw source."
                )

    # Verify standalone PART I in raw excludes Table of Contents
    toc_matches = list(re.finditer(r"(?im)^\s*(?:TABLE OF )?CONTENTS\s*\r?$", raw_text))
    toc_end_char = toc_matches[0].end() if toc_matches else None
    excludes_toc = (
        match_start_char is not None
        and (toc_end_char is None or match_start_char > toc_end_char)
    )

    # Count standalone PART I and THE END markers in raw
    raw_part_i_offsets = [m.start() for m in re.finditer(r"(?m)^PART I\r?$", raw_text)]
    raw_the_end_offsets = [m.start() for m in re.finditer(r"(?m)^THE END\r?$", raw_text)]

    passed = (
        starts_at_part_i
        and ends_at_the_end
        and boundary_ws_only_match
        and excludes_toc
    )

    return {
        "passed": passed,
        "starts_at_standalone_part_i": starts_at_part_i,
        "first_nonempty_line": first_nonempty_line,
        "ends_at_standalone_the_end": ends_at_the_end,
        "last_nonempty_line": last_nonempty_line,
        "exact_contiguous_match": exact_contiguous,
        "contiguous_match_allowing_boundary_whitespace": boundary_ws_only_match,
        "clean_leading_whitespace_chars": leading_ws_len,
        "clean_trailing_whitespace_chars": trailing_ws_len,
        "boundary_whitespace_note": boundary_whitespace_note,
        "raw_match_start_char": match_start_char,
        "raw_match_end_char": match_end_char,
        "raw_match_start_line": match_start_line,
        "raw_match_end_line": match_end_line,
        "excludes_table_of_contents": excludes_toc,
        "raw_standalone_part_i_count": len(raw_part_i_offsets),
        "raw_standalone_the_end_count": len(raw_the_end_offsets),
    }


def detect_unwanted_clean_artifacts(clean_text: str) -> dict[str, Any]:
    """Scan the cleaned document for failure artifacts and approved inline warnings.

    Failure categories: Gutenberg metadata, table of contents, appended footnote
    sections, and license sections.
    Warning categories: inline footnote markers (e.g., [1]..[9]) preserved in
    the untouched Gutenberg body text per Phase 2 policy.
    """
    findings: dict[str, dict[str, Any]] = {}
    total_failure_matches = 0

    def _collect(pattern: re.Pattern[str], max_samples: int = 10) -> tuple[int, list[dict[str, Any]]]:
        matches = list(pattern.finditer(clean_text))
        samples: list[dict[str, Any]] = []
        for match in matches[:max_samples]:
            line_no = clean_text[: match.start()].count("\n") + 1
            snippet_start = max(0, match.start() - 30)
            snippet_end = min(len(clean_text), match.end() + 30)
            samples.append(
                {
                    "line": line_no,
                    "char_offset": match.start(),
                    "matched_text": match.group(0),
                    "context": clean_text[snippet_start:snippet_end].replace("\n", "\\n"),
                }
            )
        return len(matches), samples

    for category, pattern in UNWANTED_CLEAN_PATTERNS.items():
        count, samples = _collect(pattern, max_samples=5)
        total_failure_matches += count
        findings[category] = {
            "severity": "failure",
            "count": count,
            "samples": samples,
        }

    warnings: dict[str, dict[str, Any]] = {}
    total_warning_matches = 0
    for category, pattern in WARNING_CLEAN_PATTERNS.items():
        count, samples = _collect(pattern, max_samples=15)
        total_warning_matches += count
        warnings[category] = {
            "severity": "warning",
            "count": count,
            "samples": samples,
        }

    return {
        "passed": total_failure_matches == 0,
        "total_artifact_matches": total_failure_matches,
        "total_warning_matches": total_warning_matches,
        "categories": findings,
        "warnings": warnings,
    }


def verify_pilot_against_clean(clean_text: str, pilot_text: str) -> dict[str, Any]:
    """Verify pilot Book I matches Book I in the cleaned document and has Chapters I-V."""
    stripped_pilot = pilot_text.strip()
    exact_idx = clean_text.find(pilot_text)
    exact_contiguous = exact_idx != -1

    match_start_char: int | None = None
    match_end_char: int | None = None
    match_start_line: int | None = None
    match_end_line: int | None = None
    contiguous_match = False

    if exact_contiguous:
        contiguous_match = True
        match_start_char = exact_idx
        match_end_char = exact_idx + len(pilot_text)
    elif stripped_pilot:
        stripped_idx = clean_text.find(stripped_pilot)
        if stripped_idx != -1:
            contiguous_match = True
            match_start_char = stripped_idx
            match_end_char = stripped_idx + len(stripped_pilot)

    if match_start_char is not None and match_end_char is not None:
        match_start_line = clean_text[:match_start_char].count("\n") + 1
        match_end_line = clean_text[:match_end_char].count("\n") + 1

    first_nonempty_line = (
        stripped_pilot.splitlines()[0].strip() if stripped_pilot else ""
    )
    starts_with_book_i = bool(
        re.match(r"^Book I\.\s+The History Of A Family$", first_nonempty_line, re.IGNORECASE)
    )

    # Check that Book II immediately follows the pilot extraction in clean_text
    followed_by_book_ii = False
    following_line: str | None = None
    if match_end_char is not None:
        remainder = clean_text[match_end_char:].lstrip()
        if remainder:
            following_line = remainder.splitlines()[0].strip()
            followed_by_book_ii = bool(re.match(r"^Book II\.", following_line))

    # Verify all five chapter headings are present and strictly ordered
    chapter_results: list[dict[str, Any]] = []
    offsets: list[int] = []
    all_chapters_found = True

    for label, pattern in PILOT_CHAPTER_PATTERNS:
        matches = list(pattern.finditer(pilot_text))
        if matches:
            first_match = matches[0]
            offset = first_match.start()
            offsets.append(offset)
            chapter_results.append(
                {
                    "chapter": label,
                    "found": True,
                    "occurrence_count": len(matches),
                    "char_offset": offset,
                    "line": pilot_text[:offset].count("\n") + 1,
                    "heading_preview": first_match.group(0).replace("\r\n", "\n").replace("\n", " — ").strip(),
                }
            )
        else:
            all_chapters_found = False
            chapter_results.append(
                {
                    "chapter": label,
                    "found": False,
                    "occurrence_count": 0,
                    "char_offset": None,
                    "line": None,
                    "heading_preview": None,
                }
            )

    chapters_strictly_ordered = (
        all_chapters_found
        and len(offsets) == len(PILOT_CHAPTER_PATTERNS)
        and all(offsets[i] < offsets[i + 1] for i in range(len(offsets) - 1))
    )

    passed = (
        contiguous_match
        and starts_with_book_i
        and followed_by_book_ii
        and all_chapters_found
        and chapters_strictly_ordered
    )

    return {
        "passed": passed,
        "exact_contiguous_match_in_clean": exact_contiguous,
        "contiguous_match_allowing_boundary_whitespace": contiguous_match,
        "clean_match_start_char": match_start_char,
        "clean_match_end_char": match_end_char,
        "clean_match_start_line": match_start_line,
        "clean_match_end_line": match_end_line,
        "starts_with_book_i_heading": starts_with_book_i,
        "first_nonempty_line": first_nonempty_line,
        "followed_immediately_by_book_ii": followed_by_book_ii,
        "following_line_in_clean": following_line,
        "all_five_chapters_present": all_chapters_found,
        "chapters_in_strict_order": chapters_strictly_ordered,
        "chapters": chapter_results,
    }


def inspect_reference_summary(
    text: str,
    role: str,
    expect_five_chapter_markers: bool = False,
) -> dict[str, Any]:
    """Inspect a reference summary for emptiness and obvious structural issues."""
    stripped = text.strip()
    is_non_empty = len(stripped) > 0
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()] if stripped else []
    word_count = len(stripped.split())

    anomalies: dict[str, int] = {}
    for name, pattern in REFERENCE_ANOMALY_PATTERNS.items():
        count = len(pattern.findall(text))
        if count > 0:
            anomalies[name] = count

    control_chars = sum(
        1 for ch in text if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    if control_chars > 0:
        anomalies["unexpected_control_chars"] = control_chars

    chapter_markers_found: list[int] | None = None
    chapter_markers_complete: bool | None = None
    if expect_five_chapter_markers:
        found_nums = [
            int(m.group(1))
            for m in re.finditer(r"(?i)\bChapter\s+([1-5])\b", text)
        ]
        chapter_markers_found = found_nums
        chapter_markers_complete = found_nums == [1, 2, 3, 4, 5]

    passed = (
        is_non_empty
        and len(anomalies) == 0
        and (chapter_markers_complete is not False)
    )

    return {
        "role": role,
        "passed": passed,
        "is_non_empty": is_non_empty,
        "paragraph_count": len(paragraphs),
        "whitespace_word_count": word_count,
        "structural_anomalies": anomalies,
        "expected_chapter_markers_1_to_5": chapter_markers_complete,
        "chapter_markers_found": chapter_markers_found,
        "note": (
            "Structural inspection only. Semantic accuracy, factual completeness, "
            "and human authorship are NOT verified by this script."
        ),
    }


def validate_dataset(registry: DatasetRegistry | None = None) -> dict[str, Any]:
    """Run all deterministic Phase 1 dataset validation checks."""
    reg = registry or DatasetRegistry()

    file_specs: list[tuple[str, Path]] = [
        ("raw_full_book", reg.generation_inputs.raw_full_book),
        ("clean_full_book", reg.generation_inputs.clean_full_book),
        ("pilot_book1", reg.generation_inputs.pilot_book1),
        ("full_book_reference", reg.evaluation_references.full_book_summary),
        ("pilot_book1_reference", reg.evaluation_references.pilot_book1_summary),
    ]

    files_report: dict[str, dict[str, Any]] = {}
    loaded_texts: dict[str, str] = {}
    missing_or_unreadable: list[str] = []

    for role, path in file_specs:
        record, text = inspect_text_file(path, role=role)
        files_report[role] = record
        if text is not None:
            loaded_texts[role] = text
        else:
            missing_or_unreadable.append(role)

    checks: dict[str, Any] = {}

    if "raw_full_book" in loaded_texts and "clean_full_book" in loaded_texts:
        checks["clean_vs_raw_alignment"] = verify_clean_against_raw(
            loaded_texts["raw_full_book"],
            loaded_texts["clean_full_book"],
        )
    else:
        checks["clean_vs_raw_alignment"] = {
            "passed": False,
            "skipped": True,
            "reason": "raw_full_book or clean_full_book missing/unreadable.",
        }

    if "clean_full_book" in loaded_texts:
        checks["clean_unwanted_artifacts"] = detect_unwanted_clean_artifacts(
            loaded_texts["clean_full_book"]
        )
    else:
        checks["clean_unwanted_artifacts"] = {
            "passed": False,
            "skipped": True,
            "reason": "clean_full_book missing/unreadable.",
        }

    if "clean_full_book" in loaded_texts and "pilot_book1" in loaded_texts:
        checks["pilot_vs_clean_alignment"] = verify_pilot_against_clean(
            loaded_texts["clean_full_book"],
            loaded_texts["pilot_book1"],
        )
    else:
        checks["pilot_vs_clean_alignment"] = {
            "passed": False,
            "skipped": True,
            "reason": "clean_full_book or pilot_book1 missing/unreadable.",
        }

    if "full_book_reference" in loaded_texts:
        checks["full_book_reference_structure"] = inspect_reference_summary(
            loaded_texts["full_book_reference"],
            role="full_book_reference",
            expect_five_chapter_markers=False,
        )
    else:
        checks["full_book_reference_structure"] = {
            "passed": False,
            "skipped": True,
            "reason": "full_book_reference missing/unreadable.",
        }

    if "pilot_book1_reference" in loaded_texts:
        checks["pilot_book1_reference_structure"] = inspect_reference_summary(
            loaded_texts["pilot_book1_reference"],
            role="pilot_book1_reference",
            expect_five_chapter_markers=True,
        )
    else:
        checks["pilot_book1_reference_structure"] = {
            "passed": False,
            "skipped": True,
            "reason": "pilot_book1_reference missing/unreadable.",
        }

    all_files_ok = len(missing_or_unreadable) == 0
    all_checks_passed = all_files_ok and all(
        bool(check.get("passed")) for check in checks.values()
    )

    return {
        "schema_version": "1.1.0",
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_passed": all_checks_passed,
        "all_expected_files_readable": all_files_ok,
        "missing_or_unreadable_roles": missing_or_unreadable,
        "tokenization_notice": (
            "Whitespace-delimited word counts and character counts are reported for "
            "structural verification only and are NOT model token counts. "
            "Model-specific tokenization will be implemented in Phase 2."
        ),
        "verification_scope": {
            "verified_structural_properties": [
                "Expected file existence and UTF-8 readability",
                "Deterministic SHA-256 checksums, byte sizes, character/word/line counts",
                "Cleaned document boundary alignment (PART I to THE END) and contiguous extraction from raw Gutenberg source",
                "Absence of detected Gutenberg headers, table of contents, footnotes, and license sections in cleaned text",
                "Pilot Book I contiguous extraction from cleaned text and strict ordering of Chapters I-V",
                "Reference summary non-emptiness and absence of obvious markup/error/placeholder anomalies",
            ],
            "unverified_properties": [
                "Semantic accuracy or factual fidelity of reference summaries",
                "Human authorship verification of reference summaries",
                "Copyright or redistribution permissions for reference summaries",
                "Model-specific token counts (deferred to Phase 2)",
            ],
        },
        "files": files_report,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic Phase 1 dataset integrity validation."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("."),
        help="Project root directory used to resolve relative dataset paths.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON validation report.",
    )
    args = parser.parse_args(argv)

    registry = DatasetRegistry().resolve_relative_to(args.base_dir)
    report = validate_dataset(registry=registry)
    rendered = json.dumps(report, indent=2)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Dataset validation report written to {args.output}")
    else:
        print(rendered)

    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
