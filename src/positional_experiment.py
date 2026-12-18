"""Controlled 5x5 Cyclic Latin-Square Positional Experiment (Lost in the Middle).

Uses the 5 Level-2 summaries from exp_full_book_c1024_o0_20261212T164157Z_2c19c3ed
and runs all 5 cyclic permutations (each summary appears exactly once in Slots 1..5)
under fixed generation settings (num_ctx=4096, temperature=0.1, seed=42, num_predict=768,
think=False) with neutral slot labels (slot_01..slot_05) to decouple prompt position
from narrative salience.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from src.config import PROVISIONAL_OLLAMA_ENDPOINT, SELECTED_MODEL_TAG
from src.ollama_client import GenerationOptions, LocalOllamaClient
from src.prompts import (
    INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
    build_intermediate_reduce_user_prompt,
)
from src.tokenizer import GGUFBPETokenizer, validate_context_budget

DEFAULT_SOURCE_EXP_DIR = Path("experiments/exp_full_book_c1024_o0_20261212T164157Z_2c19c3ed")
DEFAULT_RAW_OUTPUT = Path("experiments/exp_positional_latin5_2c19c3ed_L2.json")
DEFAULT_REPORT_JSON = Path("reports/phase6_positional_experiment.json")
DEFAULT_REPORT_CSV = Path("reports/phase6_positional_experiment.csv")
DEFAULT_SENSITIVITY_JSON = Path("reports/phase6_positional_sensitivity_excl_perm0.json")
DEFAULT_SENSITIVITY_CSV = Path("reports/phase6_positional_sensitivity_excl_perm0.csv")

# 15 atomic probe facts (3 strictly exclusive probes per L2 summary)
ATOMIC_PROBES: list[dict[str, str]] = [
    # reduce_L2_0001
    {"probe_id": "P1_1", "source_node": "reduce_L2_0001", "label": "Adelaida / typhus or starvation", "pattern": r"Adela[ïi]da|typhus|starvation"},
    {"probe_id": "P1_2", "source_node": "reduce_L2_0001", "label": "Yefim Polenov / Eye-Witness", "pattern": r"Polenov|Eye-Witness"},
    {"probe_id": "P1_3", "source_node": "reduce_L2_0001", "label": "Monk's bow / Sofya Ivanovna", "pattern": r"monk[’']s bow|Sofya"},
    # reduce_L2_0002
    {"probe_id": "P2_1", "source_node": "reduce_L2_0002", "label": "The Grand Inquisitor", "pattern": r"Grand Inquisitor|Inquisitor"},
    {"probe_id": "P2_2", "source_node": "reduce_L2_0002", "label": "Captain Snegiryov / 200 roubles", "pattern": r"Snegiryov|200 roubles|200 rubles"},
    {"probe_id": "P2_3", "source_node": "reduce_L2_0002", "label": "Markel / Holy Week", "pattern": r"Markel|Holy Week"},
    # reduce_L2_0003
    {"probe_id": "P3_1", "source_node": "reduce_L2_0003", "label": "Cana vision / Zossima foul odor", "pattern": r"\bCana\b|foul odor"},
    {"probe_id": "P3_2", "source_node": "reduce_L2_0003", "label": "Grushenka's one onion", "pattern": r"one onion|\bonion\b"},
    {"probe_id": "P3_3", "source_node": "reduce_L2_0003", "label": "Gold mines / Lyagavy / sells watch", "pattern": r"gold mines|Lyagavy|\bwatch\b"},
    # reduce_L2_0004
    {"probe_id": "P4_1", "source_node": "reduce_L2_0004", "label": "Kolya railway accident / Kalganov", "pattern": r"railway|Kalganov"},
    {"probe_id": "P4_2", "source_node": "reduce_L2_0004", "label": "Lost dog Zhutchka / Perezvon", "pattern": r"Perezvon|Zhutchka"},
    {"probe_id": "P4_3", "source_node": "reduce_L2_0004", "label": "Secret signals / garden room / 1,500 rubles", "pattern": r"secret signals|garden room|1,500"},
    # reduce_L2_0005
    {"probe_id": "P5_1", "source_node": "reduce_L2_0005", "label": "Paper-weight / apple tree notes", "pattern": r"paper-?weight|apple tree"},
    {"probe_id": "P5_2", "source_node": "reduce_L2_0005", "label": "Shabby man on sofa / Smerdyakov hangs himself", "pattern": r"shabby man|hangs himself|hanged himself|suicide"},
    {"probe_id": "P5_3", "source_node": "reduce_L2_0005", "label": "Fetyukovitch / Ilusha's funeral / hand in hand", "pattern": r"Fetyukovitch|funeral|hand in hand"},
]

_STOPWORDS = {
    "the", "and", "for", "that", "with", "his", "her", "from", "not", "but", "into",
    "only", "who", "whom", "their", "they", "this", "which", "while", "after", "when",
    "where", "through", "over", "under", "about", "being", "been", "have", "has", "had",
    "are", "was", "were", "will", "would", "could", "should", "than", "then", "also",
    "both", "each", "more", "most", "such", "other", "though", "yet", "still", "amid",
    "upon", "between", "within", "without", "towards", "toward", "against", "him", "she",
}


def _tokenize_words(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


def load_l2_summaries(exp_dir: Path) -> list[dict[str, Any]]:
    red = json.loads((exp_dir / "reduce_results.json").read_text(encoding="utf-8"))
    l2 = red["levels"][1]["groups"]
    if len(l2) != 5:
        raise ValueError(f"Expected 5 Level-2 groups, found {len(l2)}.")
    return [
        {
            "node_id": g["node_id"],
            "source_token_weight": g["source_token_weight"],
            "token_count": g["summary_token_count"],
            "text": g["response"]["content"].strip(),
        }
        for g in l2
    ]


def verify_exclusive_probes(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Ensure every atomic probe pattern matches ONLY its designated L2 summary."""
    violations: list[str] = []
    for probe in ATOMIC_PROBES:
        pat = re.compile(probe["pattern"], re.IGNORECASE)
        matched_nodes = [s["node_id"] for s in summaries if pat.search(s["text"])]
        if matched_nodes != [probe["source_node"]]:
            violations.append(
                f"{probe['probe_id']} expected [{probe['source_node']}], matched {matched_nodes}"
            )
    return {"passed": len(violations) == 0, "probe_count": len(ATOMIC_PROBES), "violations": violations}


def build_cyclic_latin_square(summaries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Return 5 cyclic shifts so every summary appears once in each of Slots 1..5."""
    n = len(summaries)
    return [summaries[shift:] + summaries[:shift] for shift in range(n)]


def build_permutation_prompts(
    summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic neutral-labeled prompts for all 5 cyclic permutations."""
    latin = build_cyclic_latin_square(summaries)
    prompts: list[dict[str, Any]] = []
    for idx, ordered in enumerate(latin):
        slot_order = [s["node_id"] for s in ordered]
        pairs = [(f"slot_{k + 1:02d}", s["text"]) for k, s in enumerate(ordered)]
        user_prompt = build_intermediate_reduce_user_prompt(
            ordered_summaries=pairs,
            level=3,
            group_index=0,
            total_groups=1,
            intermediate_reduce_max_tokens=512,
        )
        prompts.append(
            {
                "permutation_index": idx,
                "slot_order": slot_order,
                "user_prompt": user_prompt,
                "prompt_sha256": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
            }
        )
    return prompts


def analyze_sensitivity_excluding_truncated(
    summaries: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    *,
    configured_num_ctx: int = 4096,
    proposed_num_predict: int = 1024,
) -> dict[str, Any]:
    """Re-analyze positional runs excluding truncated responses (done_reason != 'stop').

    Explicitly reports the resulting Latin-square imbalance per slot and per summary,
    plus exact context-budget compliance for the proposed uniform output token budget.
    """
    all_node_ids = [s["node_id"] for s in summaries]
    all_slots = list(range(1, len(summaries) + 1))

    included_runs = [r for r in runs if r["response"].get("done_reason") == "stop"]
    excluded_runs = [r for r in runs if r["response"].get("done_reason") != "stop"]
    if not included_runs:
        raise ValueError("No untruncated runs (done_reason == 'stop') available for sensitivity analysis.")

    by_slot_imbalance: dict[str, Any] = {}
    for slot_idx in all_slots:
        present = [r["slot_order"][slot_idx - 1] for r in included_runs]
        missing = [nid for nid in all_node_ids if nid not in present]
        by_slot_imbalance[f"slot_{slot_idx}"] = {
            "n_summaries_present": len(present),
            "present_summaries": present,
            "missing_summary": missing,
        }

    by_summary_imbalance: dict[str, Any] = {}
    for nid in all_node_ids:
        present_slots = [r["slot_order"].index(nid) + 1 for r in included_runs if nid in r["slot_order"]]
        missing_slots = [slot_idx for slot_idx in all_slots if slot_idx not in present_slots]
        by_summary_imbalance[nid] = {
            "n_slots_present": len(present_slots),
            "present_slots": present_slots,
            "missing_slot": missing_slots,
        }

    measured_prompts = [int(r["response"]["prompt_eval_count"]) for r in runs]
    budget_checks = [
        validate_context_budget(
            formatted_prompt_tokens=pt,
            reserved_output_tokens=proposed_num_predict,
            configured_num_ctx=configured_num_ctx,
        )
        for pt in measured_prompts
    ]

    analysis = analyze_latin_square_results(summaries, included_runs)

    return {
        "excluded_permutation_indices": [r["permutation_index"] for r in excluded_runs],
        "included_permutation_indices": [r["permutation_index"] for r in included_runs],
        "design_imbalance_disclosure": {
            "note": (
                "Excluding truncated permutations breaks exact 5x5 Latin-square balance: "
                "each slot and each summary is missing the observations from the excluded permutation(s)."
            ),
            "by_slot_imbalance": by_slot_imbalance,
            "by_summary_imbalance": by_summary_imbalance,
        },
        "proposed_budget_context_validation": {
            "configured_num_ctx": configured_num_ctx,
            "proposed_num_predict": proposed_num_predict,
            "measured_prompt_eval_counts_all_5_perms": measured_prompts,
            "max_prompt_tokens": max(measured_prompts),
            "max_total_required_tokens": max(c["total_required_tokens"] for c in budget_checks),
            "min_remaining_headroom_tokens": min(c["remaining_headroom_tokens"] for c in budget_checks),
            "all_5_permutations_fit_num_ctx": all(c["fits"] for c in budget_checks),
        },
        "analysis_excluding_truncated": analysis,
    }


def validate_replication_plan(
    *,
    source_exp_dir: Path = DEFAULT_SOURCE_EXP_DIR,
    baseline_raw_artifact: Path = DEFAULT_RAW_OUTPUT,
    raw_output_path: Path,
    report_json_path: Path,
    report_csv_path: Path,
    num_ctx: int = 4096,
    num_predict: int = 1024,
) -> dict[str, Any]:
    """Validate offline that a uniform-budget replication preserves all inputs/prompts and fits num_ctx."""
    if num_ctx <= 0 or num_predict <= 0:
        raise ValueError(f"num_ctx ({num_ctx}) and num_predict ({num_predict}) must be positive integers.")

    summaries = load_l2_summaries(source_exp_dir)
    probe_check = verify_exclusive_probes(summaries)
    if not probe_check["passed"]:
        raise ValueError(f"Probe exclusivity check failed: {probe_check['violations']}")

    baseline = json.loads(baseline_raw_artifact.read_text(encoding="utf-8"))
    baseline_runs = baseline["runs"]
    if len(baseline_runs) != 5:
        raise ValueError(f"Expected 5 runs in baseline artifact {baseline_raw_artifact}, found {len(baseline_runs)}.")

    planned_prompts = build_permutation_prompts(summaries)
    per_perm_checks: list[dict[str, Any]] = []
    for planned, orig in zip(planned_prompts, baseline_runs):
        sha_matches = planned["prompt_sha256"] == orig["prompt_sha256"]
        order_matches = planned["slot_order"] == orig["slot_order"]
        measured_prompt_tokens = int(orig["response"]["prompt_eval_count"])
        b_check = validate_context_budget(
            formatted_prompt_tokens=measured_prompt_tokens,
            reserved_output_tokens=num_predict,
            configured_num_ctx=num_ctx,
        )
        per_perm_checks.append(
            {
                "permutation_index": planned["permutation_index"],
                "slot_order_matches_original": order_matches,
                "prompt_sha256_matches_original": sha_matches,
                **b_check,
            }
        )

    existing_targets = [
        str(p) for p in (raw_output_path, report_json_path, report_csv_path) if p.exists()
    ]
    all_fit = all(c["fits"] for c in per_perm_checks)
    all_match = all(
        c["slot_order_matches_original"] and c["prompt_sha256_matches_original"]
        for c in per_perm_checks
    )

    if not all_match:
        raise ValueError("Planned prompts or slot orders diverge from the original positional experiment.")
    if not all_fit:
        raise ValueError(f"One or more permutations exceed num_ctx={num_ctx} with num_predict={num_predict}.")
    if existing_targets:
        raise FileExistsError(
            f"Refusing to overwrite existing output artifact(s): {existing_targets}"
        )

    return {
        "passed": True,
        "baseline_raw_artifact": str(baseline_raw_artifact),
        "planned_outputs": {
            "raw_output": str(raw_output_path),
            "report_json": str(report_json_path),
            "report_csv": str(report_csv_path),
        },
        "configured_num_ctx": num_ctx,
        "planned_num_predict": num_predict,
        "probe_exclusivity_check": probe_check,
        "all_prompts_identical_to_original": all_match,
        "all_5_permutations_fit_num_ctx": all_fit,
        "per_permutation_checks": per_perm_checks,
    }


def compute_exclusive_vocab_by_node(summaries: list[dict[str, Any]]) -> dict[str, set[str]]:
    per_node = {s["node_id"]: _tokenize_words(s["text"]) for s in summaries}
    exclusive: dict[str, set[str]] = {}
    for nid, words in per_node.items():
        others = set().union(*(w for k, w in per_node.items() if k != nid))
        exclusive[nid] = words - others
    return exclusive


def analyze_latin_square_results(
    summaries: list[dict[str, Any]],
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute probe retention and exclusive-vocabulary recall by Slot (1..5) and by Summary (1..5)."""
    exclusive_vocab = compute_exclusive_vocab_by_node(summaries)

    cell_records: list[dict[str, Any]] = []
    for run in runs:
        out_text = run["response"]["content"].strip()
        out_words = _tokenize_words(out_text)
        for slot_idx, node_id in enumerate(run["slot_order"], start=1):
            node_probes = [p for p in ATOMIC_PROBES if p["source_node"] == node_id]
            hits = []
            for p in node_probes:
                matched = bool(re.search(p["pattern"], out_text, re.IGNORECASE))
                hits.append({"probe_id": p["probe_id"], "label": p["label"], "retained": matched})
            ex_v = exclusive_vocab[node_id]
            ex_hits = sorted(out_words & ex_v)
            ex_recall = round(len(ex_hits) / len(ex_v), 4) if ex_v else 0.0
            cell_records.append(
                {
                    "permutation_index": run["permutation_index"],
                    "slot": slot_idx,
                    "source_node": node_id,
                    "probes_retained": sum(1 for h in hits if h["retained"]),
                    "probes_total": len(hits),
                    "probe_retention_rate": round(sum(1 for h in hits if h["retained"]) / len(hits), 4),
                    "probe_details": hits,
                    "exclusive_vocab_hits": len(ex_hits),
                    "exclusive_vocab_total": len(ex_v),
                    "exclusive_vocab_recall": ex_recall,
                }
            )

    by_slot: dict[str, Any] = {}
    for slot_idx in range(1, 6):
        cells = [c for c in cell_records if c["slot"] == slot_idx]
        p_ret = sum(c["probes_retained"] for c in cells)
        p_tot = sum(c["probes_total"] for c in cells)
        mean_ex = round(sum(c["exclusive_vocab_recall"] for c in cells) / len(cells), 4)
        by_slot[f"slot_{slot_idx}"] = {
            "slot": slot_idx,
            "probes_retained": p_ret,
            "probes_total": p_tot,
            "probe_retention_percent": round(100.0 * p_ret / p_tot, 2),
            "mean_exclusive_vocab_recall": mean_ex,
            "per_summary": {c["source_node"]: f"{c['probes_retained']}/{c['probes_total']}" for c in cells},
        }

    by_summary: dict[str, Any] = {}
    for s in summaries:
        nid = s["node_id"]
        cells = [c for c in cell_records if c["source_node"] == nid]
        p_ret = sum(c["probes_retained"] for c in cells)
        p_tot = sum(c["probes_total"] for c in cells)
        mean_ex = round(sum(c["exclusive_vocab_recall"] for c in cells) / len(cells), 4)
        by_summary[nid] = {
            "source_node": nid,
            "probes_retained": p_ret,
            "probes_total": p_tot,
            "probe_retention_percent": round(100.0 * p_ret / p_tot, 2),
            "mean_exclusive_vocab_recall": mean_ex,
            "per_slot": {f"slot_{c['slot']}": f"{c['probes_retained']}/{c['probes_total']}" for c in cells},
        }

    edge_slots = [c for c in cell_records if c["slot"] in (1, 5)]
    middle_slots = [c for c in cell_records if c["slot"] in (2, 3, 4)]
    edge_probe_pct = round(100.0 * sum(c["probes_retained"] for c in edge_slots) / sum(c["probes_total"] for c in edge_slots), 2)
    mid_probe_pct = round(100.0 * sum(c["probes_retained"] for c in middle_slots) / sum(c["probes_total"] for c in middle_slots), 2)
    edge_ex_mean = round(sum(c["exclusive_vocab_recall"] for c in edge_slots) / len(edge_slots), 4)
    mid_ex_mean = round(sum(c["exclusive_vocab_recall"] for c in middle_slots) / len(middle_slots), 4)

    return {
        "by_slot": by_slot,
        "by_summary": by_summary,
        "edge_vs_middle": {
            "edge_slots_1_and_5_probe_retention_percent": edge_probe_pct,
            "middle_slots_2_3_4_probe_retention_percent": mid_probe_pct,
            "probe_retention_delta_edge_minus_middle_pp": round(edge_probe_pct - mid_probe_pct, 2),
            "edge_slots_1_and_5_mean_exclusive_vocab_recall": edge_ex_mean,
            "middle_slots_2_3_4_mean_exclusive_vocab_recall": mid_ex_mean,
            "exclusive_vocab_delta_edge_minus_middle": round(edge_ex_mean - mid_ex_mean, 4),
        },
        "cells": cell_records,
    }


def run_experiment(
    *,
    source_exp_dir: Path = DEFAULT_SOURCE_EXP_DIR,
    raw_output_path: Path = DEFAULT_RAW_OUTPUT,
    report_json_path: Path = DEFAULT_REPORT_JSON,
    report_csv_path: Path = DEFAULT_REPORT_CSV,
    model_tag: str = SELECTED_MODEL_TAG,
    endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
    num_ctx: int = 4096,
    temperature: float = 0.1,
    seed: int = 42,
    num_predict: int = 768,
    verify_only: bool = False,
) -> dict[str, Any]:
    if num_ctx <= 0 or num_predict <= 0:
        raise ValueError(f"num_ctx ({num_ctx}) and num_predict ({num_predict}) must be positive integers.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}.")

    summaries = load_l2_summaries(source_exp_dir)
    probe_check = verify_exclusive_probes(summaries)
    if not probe_check["passed"]:
        raise ValueError(f"Probe exclusivity check failed: {probe_check['violations']}")
    if verify_only:
        return {"probe_check": probe_check, "summary_count": len(summaries)}

    for target_path in (raw_output_path, report_json_path, report_csv_path):
        if target_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing positional experiment artifact: {target_path}. "
                "Pass separate --raw-output, --report-json, and --report-csv paths to preserve prior results."
            )

    planned_prompts = build_permutation_prompts(summaries)

    # Pre-execution exact context-budget validation for all 5 permutations
    tokenizer = GGUFBPETokenizer.from_ollama(model_tag, endpoint=endpoint)
    prepared_prompts: list[tuple[int, list[str], str, dict[str, Any]]] = []
    budget_checks: list[dict[str, Any]] = []
    for item in planned_prompts:
        idx = item["permutation_index"]
        slot_order = item["slot_order"]
        user_prompt = item["user_prompt"]
        p_counts = tokenizer.count_chat_request_tokens(
            system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            think=False,
        )
        b_check = validate_context_budget(
            formatted_prompt_tokens=p_counts["formatted_prompt_tokens"],
            reserved_output_tokens=num_predict,
            configured_num_ctx=num_ctx,
            model_max_context_length=tokenizer.provenance.reported_max_context_length,
        )
        if not b_check["fits"]:
            raise ValueError(
                f"Permutation {idx} exceeds num_ctx={num_ctx}: "
                f"prompt={p_counts['formatted_prompt_tokens']} + num_predict={num_predict}"
            )
        budget_checks.append({"permutation_index": idx, **b_check})
        prepared_prompts.append((idx, slot_order, user_prompt, b_check))

    client = LocalOllamaClient(endpoint=endpoint, timeout_seconds=600.0)
    opts = GenerationOptions(
        num_ctx=num_ctx,
        temperature=temperature,
        seed=seed,
        num_predict=num_predict,
        think=False,
    )

    runs: list[dict[str, Any]] = []
    for idx, slot_order, user_prompt, b_check in prepared_prompts:
        print(
            f"[Positional {idx + 1}/5] num_predict={num_predict} "
            f"(prompt={b_check['formatted_prompt_tokens']}, headroom={b_check['remaining_headroom_tokens']}) "
            f"Order: {slot_order} ...",
            flush=True,
        )
        resp = client.chat(
            model_tag=model_tag,
            system_prompt=INTERMEDIATE_REDUCE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            options=opts,
        )
        runs.append(
            {
                "permutation_index": idx,
                "slot_order": slot_order,
                "prompt_sha256": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
                "context_budget_check": b_check,
                "response": resp.to_dict(),
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )

    analysis = analyze_latin_square_results(summaries, runs)

    raw_payload = {
        "schema_version": "1.0.0",
        "experiment_type": "controlled_5x5_cyclic_latin_square_positional",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_experiment_dir": str(source_exp_dir),
        "config": {
            "model_tag": model_tag,
            "num_ctx": num_ctx,
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
            "think": False,
            "neutral_slot_labels": True,
        },
        "probe_exclusivity_check": probe_check,
        "context_budget_validation": budget_checks,
        "runs": runs,
    }
    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_output_path.write_text(json.dumps(raw_payload, indent=2) + "\n", encoding="utf-8")

    report_payload = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_artifact": str(raw_output_path),
        "source_experiment_dir": str(source_exp_dir),
        "config": raw_payload["config"],
        "probe_exclusivity_check": probe_check,
        "context_budget_validation": budget_checks,
        "run_metadata": [
            {
                "permutation_index": r["permutation_index"],
                "slot_order": r["slot_order"],
                "done_reason": r["response"]["done_reason"],
                "prompt_eval_count": r["response"]["prompt_eval_count"],
                "eval_count": r["response"]["eval_count"],
                "total_duration_s": round((r["response"]["total_duration_ns"] or 0) / 1e9, 3),
                "output_word_count": len(r["response"]["content"].split()),
            }
            for r in runs
        ],
        "analysis": analysis,
    }
    report_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_json_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "permutation_index",
        "slot",
        "source_node",
        "probes_retained",
        "probes_total",
        "probe_retention_rate",
        "exclusive_vocab_hits",
        "exclusive_vocab_total",
        "exclusive_vocab_recall",
    ]
    with report_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for cell in analysis["cells"]:
            writer.writerow({k: cell[k] for k in csv_fields})

    return report_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Controlled 5x5 Cyclic Latin-Square Lost-in-the-Middle Positional Experiment."
    )
    parser.add_argument("--verify-only", action="store_true", help="Verify probe exclusivity offline only.")
    parser.add_argument(
        "--validate-replication-from",
        type=Path,
        default=None,
        help="Offline pre-execution check: verify prompt SHA-256 identity, context budget, and separate output paths against an existing raw positional artifact (no inference).",
    )
    parser.add_argument(
        "--sensitivity-from",
        type=Path,
        default=None,
        help="Offline sensitivity analysis: exclude truncated runs (done_reason != 'stop') from an existing raw positional artifact and print imbalance/metrics (no inference).",
    )
    parser.add_argument("--num-predict", type=int, default=768, help="Uniform output token budget for all 5 permutations.")
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_OUTPUT)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--report-csv", type=Path, default=DEFAULT_REPORT_CSV)
    args = parser.parse_args(argv)

    if args.validate_replication_from is not None:
        res = validate_replication_plan(
            baseline_raw_artifact=args.validate_replication_from,
            raw_output_path=args.raw_output,
            report_json_path=args.report_json,
            report_csv_path=args.report_csv,
            num_predict=args.num_predict,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.sensitivity_from is not None:
        summaries = load_l2_summaries(DEFAULT_SOURCE_EXP_DIR)
        raw_payload = json.loads(args.sensitivity_from.read_text(encoding="utf-8"))
        res = analyze_sensitivity_excluding_truncated(
            summaries,
            raw_payload["runs"],
            configured_num_ctx=raw_payload["config"]["num_ctx"],
            proposed_num_predict=args.num_predict,
        )
        print(json.dumps(res, indent=2))
        return 0

    res = run_experiment(
        raw_output_path=args.raw_output,
        report_json_path=args.report_json,
        report_csv_path=args.report_csv,
        num_predict=args.num_predict,
        verify_only=args.verify_only,
    )
    print(json.dumps(res.get("analysis", res), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
