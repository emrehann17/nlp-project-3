"""Single-command resumable runner for the full-book Phase 5 experiment suite.

Executes sequentially:
  1. Full-book naive truncated baseline
  2. Full-book Map-Reduce (2560 tokens, 0 overlap, balanced source-weight reduce)
  3. Full-book Map-Reduce (1024 tokens, 0 overlap, balanced source-weight reduce)
  4. Offline freeze-and-hash + reproducible ROUGE-1 / ROUGE-2 / ROUGE-L evaluation

Persists progress in ``experiments/phase5_full_book_suite_state.json`` so that
re-running the exact same command safely resumes any interrupted Map-Reduce run
without repeating completed stages or overwriting prior artifacts.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.baseline import run_truncated_baseline
from src.config import (
    DatasetRegistry,
    PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS,
    PROVISIONAL_MAP_MAX_TOKENS,
    PROVISIONAL_NUM_CTX,
    PROVISIONAL_OLLAMA_ENDPOINT,
    PROVISIONAL_SEED,
    PROVISIONAL_TEMPERATURE,
    SELECTED_MODEL_TAG,
)
from src.map_reduce import (
    MapReduceRunConfig,
    _load_forbidden_reference_snippets,
    run_map_reduce_experiment,
)
from src.metrics import evaluate_pilot_comparison
from src.ollama_client import LocalOllamaClient
from src.tokenizer import GGUFBPETokenizer

DEFAULT_STATE_PATH = Path("experiments/phase5_full_book_suite_state.json")
DEFAULT_FROZEN_PATH = Path("experiments/phase5_full_book_frozen_summaries.json")
DEFAULT_JSON_OUT = Path("reports/phase5_full_book_comparison.json")
DEFAULT_CSV_OUT = Path("reports/phase5_full_book_comparison.csv")
DEFAULT_MAP_RETRY_MAX_TOKENS = 384
DEFAULT_INTERMEDIATE_REDUCE_RETRY_MAX_TOKENS = 768
DEFAULT_FINAL_REDUCE_RETRY_MAX_TOKENS = 2048


def _load_state(state_path: Path) -> dict[str, Any]:
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0.0",
        "dataset_name": "full_book",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stages": {
            "A_full_book_baseline": {"status": "pending", "experiment_dir": None},
            "C_full_book_2560_balanced": {"status": "pending", "experiment_dir": None},
            "B_full_book_1024_balanced": {"status": "pending", "experiment_dir": None},
            "rouge_evaluation": {"status": "pending", "json_output": None, "csv_output": None},
        },
    }


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _detect_existing_dir(stage_info: dict[str, Any], output_root: Path, prefix: str) -> Path | None:
    """Return recorded experiment_dir if present on disk."""
    recorded = stage_info.get("experiment_dir")
    if recorded:
        p = Path(recorded)
        if p.is_dir():
            return p
    return None


def run_full_book_suite(
    *,
    base_dir: Path = Path("."),
    output_root: Path = Path("experiments"),
    state_path: Path = DEFAULT_STATE_PATH,
    frozen_output: Path = DEFAULT_FROZEN_PATH,
    json_output: Path = DEFAULT_JSON_OUT,
    csv_output: Path = DEFAULT_CSV_OUT,
    endpoint: str = PROVISIONAL_OLLAMA_ENDPOINT,
    model_tag: str = SELECTED_MODEL_TAG,
    num_ctx: int = PROVISIONAL_NUM_CTX,
    temperature: float = PROVISIONAL_TEMPERATURE,
    seed: int = PROVISIONAL_SEED,
    map_max_tokens: int = PROVISIONAL_MAP_MAX_TOKENS,
    map_retry_max_tokens: int | None = DEFAULT_MAP_RETRY_MAX_TOKENS,
    intermediate_reduce_max_tokens: int = PROVISIONAL_INTERMEDIATE_REDUCE_MAX_TOKENS,
    intermediate_reduce_retry_max_tokens: int | None = DEFAULT_INTERMEDIATE_REDUCE_RETRY_MAX_TOKENS,
    final_reduce_max_tokens: int = PROVISIONAL_FINAL_REDUCE_MAX_TOKENS,
    final_reduce_retry_max_tokens: int | None = DEFAULT_FINAL_REDUCE_RETRY_MAX_TOKENS,
    tokenizer: GGUFBPETokenizer | None = None,
    client: LocalOllamaClient | None = None,
) -> dict[str, Any]:
    """Run or safely resume all 3 full-book experiments + offline ROUGE evaluation."""
    state = _load_state(state_path)
    stages = state["stages"]

    registry = DatasetRegistry().resolve_relative_to(base_dir)
    tok = tokenizer or GGUFBPETokenizer.from_ollama(model_tag, endpoint=endpoint)
    ollama_client = client or LocalOllamaClient(
        endpoint=endpoint,
        timeout_seconds=600.0,
        forbidden_reference_substrings=_load_forbidden_reference_snippets(registry),
    )

    # --- Stage 1: Full-Book Naive Truncated Baseline ---
    s_base = stages["A_full_book_baseline"]
    if s_base.get("status") == "completed" and s_base.get("experiment_dir") and Path(s_base["experiment_dir"]).is_dir():
        print(f"[Suite 1/4] Baseline already completed: {s_base['experiment_dir']}")
    else:
        print("[Suite 1/4] Running full-book naive truncated baseline...")
        base_res = run_truncated_baseline(
            dataset_name="full_book",
            model_tag=model_tag,
            endpoint=endpoint,
            num_ctx=num_ctx,
            temperature=temperature,
            seed=seed,
            final_max_tokens=final_reduce_max_tokens,
            think=False,
            base_dir=base_dir,
            output_root=output_root,
            tokenizer=tok,
            client=ollama_client,
        )
        s_base["experiment_dir"] = base_res["experiment_dir"]
        s_base["experiment_id"] = base_res["experiment_id"]
        s_base["status"] = base_res["status"]
        _save_state(state_path, state)
        if base_res["status"] != "completed":
            raise RuntimeError(f"Full-book baseline did not complete: {base_res}")

    # --- Stages 2 & 3: Map-Reduce 2560+balanced, then 1024+balanced ---
    mr_specs = [
        ("C_full_book_2560_balanced", 2560, "exp_full_book_c2560_o0_", "2/4"),
        ("B_full_book_1024_balanced", 1024, "exp_full_book_c1024_o0_", "3/4"),
    ]

    for stage_key, chunk_budget, dir_prefix, step_label in mr_specs:
        s_mr = stages[stage_key]
        if s_mr.get("status") == "completed" and s_mr.get("experiment_dir") and Path(s_mr["experiment_dir"]).is_dir():
            print(f"[Suite {step_label}] {stage_key} already completed: {s_mr['experiment_dir']}")
            continue

        cfg = MapReduceRunConfig(
            dataset_name="full_book",
            model_tag=model_tag,
            ollama_endpoint=endpoint,
            num_ctx=num_ctx,
            temperature=temperature,
            seed=seed,
            think=False,
            chunk_token_budget=chunk_budget,
            overlap_tokens=0,
            map_max_tokens=map_max_tokens,
            map_retry_max_tokens=map_retry_max_tokens,
            intermediate_reduce_max_tokens=intermediate_reduce_max_tokens,
            intermediate_reduce_retry_max_tokens=intermediate_reduce_retry_max_tokens,
            final_reduce_max_tokens=final_reduce_max_tokens,
            final_reduce_retry_max_tokens=final_reduce_retry_max_tokens,
            reduce_grouping_strategy="balanced",
        )

        resume_dir = _detect_existing_dir(s_mr, output_root, dir_prefix)
        if resume_dir is not None:
            print(f"[Suite {step_label}] Resuming {stage_key} from {resume_dir}...")
        else:
            print(f"[Suite {step_label}] Starting {stage_key} (chunk_budget={chunk_budget}, balanced)...")

        try:
            mr_res = run_map_reduce_experiment(
                cfg=cfg,
                base_dir=base_dir,
                output_root=output_root,
                tokenizer=tok,
                client=ollama_client,
                resume_dir=resume_dir,
                verbose=True,
            )
        except BaseException as exc:
            # Record any newly created experiment_dir so next invocation resumes cleanly
            if not s_mr.get("experiment_dir") and output_root.is_dir():
                newest = sorted(
                    [p for p in output_root.iterdir() if p.is_dir() and p.name.startswith(dir_prefix)],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if newest:
                    s_mr["experiment_dir"] = str(newest[0])
            s_mr["status"] = "failed_or_interrupted"
            s_mr["last_error"] = str(exc)
            _save_state(state_path, state)
            raise

        s_mr["experiment_dir"] = mr_res["experiment_dir"]
        s_mr["experiment_id"] = mr_res["experiment_id"]
        s_mr["status"] = mr_res["status"]
        s_mr.pop("last_error", None)
        _save_state(state_path, state)

    # --- Stage 4: Freeze, Hash, and Offline ROUGE-1 / ROUGE-2 / ROUGE-L Evaluation ---
    print("[Suite 4/4] Freezing summaries and running reproducible ROUGE evaluation...")
    report = evaluate_pilot_comparison(
        dataset_name="full_book",
        methods=[
            ("A_full_book_baseline", Path(stages["A_full_book_baseline"]["experiment_dir"])),
            ("B_full_book_1024_balanced", Path(stages["B_full_book_1024_balanced"]["experiment_dir"])),
            ("C_full_book_2560_balanced", Path(stages["C_full_book_2560_balanced"]["experiment_dir"])),
        ],
        base_dir=base_dir,
        frozen_manifest_path=frozen_output,
        json_output_path=json_output,
        csv_output_path=csv_output,
    )
    stages["rouge_evaluation"] = {
        "status": "completed",
        "frozen_output": str(frozen_output),
        "json_output": str(json_output),
        "csv_output": str(csv_output),
    }
    _save_state(state_path, state)

    print(f"[Suite DONE] Comparison written to {json_output} and {csv_output}")
    return {
        "status": "completed",
        "state_path": str(state_path),
        "json_output": str(json_output),
        "csv_output": str(csv_output),
        "evaluated_methods": [r["method"] for r in report["results"]],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-command resumable runner for the full-book Phase 5 experiment suite."
    )
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--endpoint", default=PROVISIONAL_OLLAMA_ENDPOINT)
    parser.add_argument("--model", default=SELECTED_MODEL_TAG)
    args = parser.parse_args(argv)

    result = run_full_book_suite(
        base_dir=args.base_dir,
        output_root=args.output_dir,
        state_path=args.state_file,
        endpoint=args.endpoint,
        model_tag=args.model,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
