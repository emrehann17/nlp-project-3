"""Reproducible ROUGE-1, ROUGE-2, and ROUGE-L evaluation module and CLI (Phase 4).

Evaluation references are loaded exclusively in this module and are never
exposed to generation prompts or written into public report artifacts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import json
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer

from src.config import ALLOWED_DATASETS, DatasetRegistry
from src.map_reduce import compute_implementation_fingerprint
from src.prompts import compute_prompts_fingerprint

ROUGE_METRICS: tuple[str, ...] = ("rouge1", "rouge2", "rougeL")
ROUGE_USE_STEMMER = True


class EvaluationError(ValueError):
    """Raised when evaluation inputs, experiment artifacts, or equivalence checks are invalid."""


@dataclass(frozen=True)
class RougeConfig:
    """Explicit, immutable ROUGE configuration defined prior to scoring."""

    metrics: tuple[str, ...] = ROUGE_METRICS
    use_stemmer: bool = ROUGE_USE_STEMMER

    def to_dict(self) -> dict[str, Any]:
        try:
            pkg_version = importlib_metadata.version("rouge-score")
        except importlib_metadata.PackageNotFoundError:
            pkg_version = "unknown"
        return {
            "library": "rouge-score",
            "library_version": pkg_version,
            "metrics": list(self.metrics),
            "rouge_l_variant": "standard_rougeL_not_rougeLsum",
            "use_stemmer": self.use_stemmer,
            "normalization_and_tokenization": (
                "rouge_score default tokenizer: lowercase, non-alphanumeric stripped, "
                "Porter stemming enabled"
                if self.use_stemmer
                else "rouge_score default tokenizer: lowercase, non-alphanumeric stripped, no stemming"
            ),
            "aggregation": "single_summary_direct_no_bootstrap",
        }


def compute_rouge_scores(
    *,
    reference_text: str,
    candidate_text: str,
    config: RougeConfig | None = None,
) -> dict[str, Any]:
    """Compute ROUGE-1, ROUGE-2, and standard ROUGE-L (P, R, F1) on original texts.

    Never alters, rewrites, or filters candidate or reference text.
    """
    if not isinstance(reference_text, str) or not reference_text.strip():
        raise EvaluationError("reference_text must be a non-empty string.")
    if not isinstance(candidate_text, str) or not candidate_text.strip():
        raise EvaluationError("candidate_text must be a non-empty string.")

    cfg = config or RougeConfig()
    scorer = rouge_scorer.RougeScorer(list(cfg.metrics), use_stemmer=cfg.use_stemmer)
    scores = scorer.score(reference_text, candidate_text)

    ref_words = len(reference_text.split())
    cand_words = len(candidate_text.split())
    length_ratio = round(cand_words / ref_words, 4) if ref_words > 0 else 0.0

    formatted: dict[str, dict[str, float]] = {}
    for metric_name in cfg.metrics:
        s = scores[metric_name]
        formatted[metric_name] = {
            "precision": round(float(s.precision), 6),
            "recall": round(float(s.recall), 6),
            "f1": round(float(s.fmeasure), 6),
        }

    return {
        "rouge_config": cfg.to_dict(),
        "candidate_word_count": cand_words,
        "reference_word_count": ref_words,
        "length_ratio_cand_to_ref": length_ratio,
        "scores": formatted,
    }


def verify_map_reduce_equivalence(
    *,
    exp_dir: Path,
    base_dir: Path,
    expected_dataset: str,
    expected_model_tag: str,
    expected_model_digest: str,
    expected_chunk_budget: int,
    expected_num_ctx: int = 4096,
    expected_temperature: float = 0.1,
    expected_seed: int = 42,
    expected_map_max_tokens: int = 256,
    expected_intermediate_reduce_max_tokens: int = 512,
    expected_final_reduce_max_tokens: int = 1536,
) -> dict[str, Any]:
    """Verify an existing Map-Reduce experiment matches current source, model, prompts, and code."""
    manifest_path = exp_dir / "experiment_manifest.json"
    final_path = exp_dir / "final_result.json"
    if not manifest_path.is_file() or not final_path.is_file():
        return {
            "equivalent": False,
            "mismatches": ["Missing experiment_manifest.json or final_result.json"],
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fp = manifest.get("fingerprints", {})
    cfg = fp.get("config", {})

    registry = DatasetRegistry().resolve_relative_to(base_dir)
    source_path = registry.generation_inputs.get_source_path(expected_dataset)
    expected_source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    expected_prompts_fp = compute_prompts_fingerprint(
        map_max_tokens=expected_map_max_tokens,
        intermediate_reduce_max_tokens=expected_intermediate_reduce_max_tokens,
        final_reduce_max_tokens=expected_final_reduce_max_tokens,
    )
    expected_impl_fp = compute_implementation_fingerprint(base_dir)

    checks = {
        "status_completed": manifest.get("status") == "completed",
        "source_sha256": fp.get("source_sha256") == expected_source_sha,
        "model_tag": fp.get("model_tag") == expected_model_tag,
        "model_digest": fp.get("model_digest") == expected_model_digest,
        "prompts_fingerprint": fp.get("prompts_fingerprint") == expected_prompts_fp,
        "implementation_fingerprint": fp.get("implementation_fingerprint") == expected_impl_fp,
        "chunk_token_budget": cfg.get("chunk_token_budget") == expected_chunk_budget,
        "overlap_tokens": cfg.get("overlap_tokens") == 0,
        "num_ctx": cfg.get("num_ctx") == expected_num_ctx,
        "temperature": cfg.get("temperature") == expected_temperature,
        "seed": cfg.get("seed") == expected_seed,
        "think_false": cfg.get("think") is False,
        "map_max_tokens": cfg.get("map_max_tokens") == expected_map_max_tokens,
        "intermediate_reduce_max_tokens": (
            cfg.get("intermediate_reduce_max_tokens") == expected_intermediate_reduce_max_tokens
        ),
        "final_reduce_max_tokens": cfg.get("final_reduce_max_tokens") == expected_final_reduce_max_tokens,
    }
    mismatches = [k for k, ok in checks.items() if not ok]
    return {
        "equivalent": len(mismatches) == 0,
        "experiment_id": manifest.get("experiment_id"),
        "created_at_utc": manifest.get("created_at_utc"),
        "checks": checks,
        "mismatches": mismatches,
    }


def _extract_experiment_record(method_label: str, exp_dir: Path) -> dict[str, Any]:
    """Load standardized execution metrics and summary text from a baseline or Map-Reduce run."""
    baseline_file = exp_dir / "baseline_result.json"
    final_file = exp_dir / "final_result.json"

    if baseline_file.is_file():
        data = json.loads(baseline_file.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            raise EvaluationError(
                f"Baseline experiment {exp_dir} is not completed (status={data.get('status')!r})."
            )
        summary_text = data["final_summary"]["text"]
        resp = data["response"]
        gen_time_s = round((resp.get("eval_duration_ns") or 0) / 1e9, 3)
        trunc_count = 1 if resp.get("done_reason") == "length" else 0
        trunc_info = data["truncation"]
        return {
            "method": method_label,
            "experiment_id": data["experiment_id"],
            "experiment_dir": str(exp_dir),
            "dataset_name": data["dataset_name"],
            "source_sha256": data["source_sha256"],
            "completed_at_utc": data["completed_at_utc"],
            "status": data["status"],
            "source_coverage_percent": trunc_info["token_coverage_percent"],
            "source_tokens_supplied": trunc_info["supplied_prefix_tokens"],
            "total_source_tokens": trunc_info["total_source_tokens"],
            "chunk_count": 1,
            "map_requests": 0,
            "intermediate_reduce_requests": 0,
            "final_requests": 1,
            "reduction_depth": 0,
            "total_prompt_eval_tokens": data["totals"]["total_prompt_eval_tokens"],
            "total_generated_tokens": data["totals"]["total_generated_tokens"],
            "generation_duration_seconds": gen_time_s,
            "total_duration_seconds": data["totals"]["total_duration_seconds"],
            "output_truncation_count": trunc_count,
            "final_summary_word_count": data["final_summary"]["word_count"],
            "final_summary_token_count": data["final_summary"]["token_count"],
            "final_summary_sha256": hashlib.sha256(summary_text.encode("utf-8")).hexdigest(),
            "final_summary_text": summary_text,
        }

    if final_file.is_file():
        data = json.loads(final_file.read_text(encoding="utf-8"))
        if data.get("status") != "completed":
            raise EvaluationError(
                f"Map-Reduce experiment {exp_dir} is not completed (status={data.get('status')!r})."
            )
        map_data = json.loads((exp_dir / "map_results.json").read_text(encoding="utf-8"))
        reduce_file = exp_dir / "reduce_results.json"
        reduce_data = (
            json.loads(reduce_file.read_text(encoding="utf-8"))
            if reduce_file.is_file()
            else {"levels": []}
        )

        all_resps: list[dict[str, Any]] = [r["response"] for r in map_data.get("completed", [])]
        for lvl in reduce_data.get("levels", []):
            for grp in lvl.get("groups", []):
                all_resps.append(grp["response"])
        all_resps.append(data["final_reduce_request"]["response"])

        gen_time_s = round(sum((r.get("eval_duration_ns") or 0) for r in all_resps) / 1e9, 3)
        trunc_count = sum(1 for r in all_resps if r.get("done_reason") == "length")
        summary_text = data["final_summary"]["text"]
        coverage_pct = 100.0 if data.get("all_source_chunks_represented") else 0.0

        return {
            "method": method_label,
            "experiment_id": data["experiment_id"],
            "experiment_dir": str(exp_dir),
            "dataset_name": data["dataset_name"],
            "source_sha256": data["source_sha256"],
            "completed_at_utc": data["completed_at_utc"],
            "status": data["status"],
            "source_coverage_percent": coverage_pct,
            "source_tokens_supplied": data["source_token_count"],
            "total_source_tokens": data["source_token_count"],
            "chunk_count": data["chunk_count"],
            "map_requests": data["totals"]["map_requests"],
            "intermediate_reduce_requests": data["totals"]["intermediate_reduce_requests"],
            "final_requests": data["totals"]["final_reduce_requests"],
            "reduction_depth": data["intermediate_reduce_levels"],
            "total_prompt_eval_tokens": data["totals"]["total_prompt_eval_tokens"],
            "total_generated_tokens": data["totals"]["total_generated_tokens"],
            "generation_duration_seconds": gen_time_s,
            "total_duration_seconds": data["totals"]["total_duration_seconds"],
            "output_truncation_count": trunc_count,
            "final_summary_word_count": data["final_summary"]["word_count"],
            "final_summary_token_count": data["final_summary"]["token_count"],
            "final_summary_sha256": hashlib.sha256(summary_text.encode("utf-8")).hexdigest(),
            "final_summary_text": summary_text,
        }

    raise EvaluationError(f"Unrecognized experiment directory (no result JSON found): {exp_dir}")


def evaluate_pilot_comparison(
    *,
    dataset_name: str,
    methods: list[tuple[str, Path]],
    base_dir: Path,
    frozen_manifest_path: Path,
    json_output_path: Path,
    csv_output_path: Path,
    rouge_config: RougeConfig | None = None,
    notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Freeze & hash generated summaries first, then evaluate against the reference summary."""
    if dataset_name not in ALLOWED_DATASETS:
        raise EvaluationError(f"Unknown dataset_name {dataset_name!r}.")

    # Step 1: Load ONLY generated summaries and freeze + hash BEFORE reading reference summary
    extracted = [_extract_experiment_record(label, path) for label, path in methods]
    frozen_payload = {
        "schema_version": "1.0.0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "note": "Summaries frozen and SHA-256 hashed prior to reading evaluation reference.",
        "summaries": [
            {
                "method": rec["method"],
                "experiment_id": rec["experiment_id"],
                "completed_at_utc": rec["completed_at_utc"],
                "final_summary_word_count": rec["final_summary_word_count"],
                "final_summary_token_count": rec["final_summary_token_count"],
                "final_summary_sha256": rec["final_summary_sha256"],
            }
            for rec in extracted
        ],
    }
    frozen_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_manifest_path.write_text(json.dumps(frozen_payload, indent=2) + "\n", encoding="utf-8")

    # Step 2: Load evaluation reference exclusively for ROUGE scoring (never exported verbatim)
    registry = DatasetRegistry().resolve_relative_to(base_dir)
    ref_path = registry.evaluation_references.get_reference_path(dataset_name)
    if not ref_path.is_file():
        raise EvaluationError(f"Evaluation reference file not found: {ref_path}")
    reference_text = ref_path.read_text(encoding="utf-8")
    reference_sha256 = hashlib.sha256(ref_path.read_bytes()).hexdigest()

    cfg = rouge_config or RougeConfig()
    rows: list[dict[str, Any]] = []
    for rec in extracted:
        rouge_res = compute_rouge_scores(
            reference_text=reference_text,
            candidate_text=rec["final_summary_text"],
            config=cfg,
        )
        row = {k: v for k, v in rec.items() if k != "final_summary_text"}
        row["reference_word_count"] = rouge_res["reference_word_count"]
        row["length_ratio_cand_to_ref"] = rouge_res["length_ratio_cand_to_ref"]
        row["rouge"] = rouge_res["scores"]
        rows.append(row)

    report = {
        "schema_version": "1.0.0",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "reference_metadata": {
            "path": str(ref_path),
            "sha256": reference_sha256,
            "word_count": len(reference_text.split()),
            "note": "Reference text intentionally excluded from public report artifacts.",
        },
        "frozen_summaries_manifest": str(frozen_manifest_path),
        "rouge_config": cfg.to_dict(),
        "notes": notes or {},
        "results": rows,
    }

    json_output_path.parent.mkdir(parents=True, exist_ok=True)
    json_output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "method",
        "experiment_id",
        "status",
        "source_coverage_percent",
        "chunk_count",
        "map_requests",
        "intermediate_reduce_requests",
        "final_requests",
        "reduction_depth",
        "total_prompt_eval_tokens",
        "total_generated_tokens",
        "generation_duration_seconds",
        "total_duration_seconds",
        "output_truncation_count",
        "final_summary_word_count",
        "final_summary_token_count",
        "reference_word_count",
        "length_ratio_cand_to_ref",
        "rouge1_precision",
        "rouge1_recall",
        "rouge1_f1",
        "rouge2_precision",
        "rouge2_recall",
        "rouge2_f1",
        "rougeL_precision",
        "rougeL_recall",
        "rougeL_f1",
        "final_summary_sha256",
    ]
    csv_output_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            flat = {k: row[k] for k in csv_fields if k in row}
            for metric_name in ("rouge1", "rouge2", "rougeL"):
                flat[f"{metric_name}_precision"] = row["rouge"][metric_name]["precision"]
                flat[f"{metric_name}_recall"] = row["rouge"][metric_name]["recall"]
                flat[f"{metric_name}_f1"] = row["rouge"][metric_name]["f1"]
            writer.writerow(flat)

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible offline ROUGE-1, ROUGE-2, and ROUGE-L evaluation CLI."
    )
    parser.add_argument("--dataset", choices=ALLOWED_DATASETS, default="book1")
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Method specification in the form 'label=path/to/experiment_dir'. Repeat for multiple methods.",
    )
    parser.add_argument(
        "--frozen-output",
        type=Path,
        default=Path("experiments/phase4_frozen_summaries.json"),
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=Path("reports/phase4_pilot_comparison.json"),
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=Path("reports/phase4_pilot_comparison.csv"),
    )
    args = parser.parse_args(argv)

    parsed_methods: list[tuple[str, Path]] = []
    for item in args.method:
        if "=" not in item:
            raise EvaluationError(f"Expected 'label=path' for --method, got {item!r}.")
        label, path_str = item.split("=", 1)
        parsed_methods.append((label.strip(), Path(path_str.strip())))

    report = evaluate_pilot_comparison(
        dataset_name=args.dataset,
        methods=parsed_methods,
        base_dir=args.base_dir,
        frozen_manifest_path=args.frozen_output,
        json_output_path=args.json_output,
        csv_output_path=args.csv_output,
    )
    print(json.dumps({"evaluated_methods": [r["method"] for r in report["results"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
