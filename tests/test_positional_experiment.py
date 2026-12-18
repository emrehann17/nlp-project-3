"""Offline unit tests for the 5x5 Cyclic Latin-Square positional experiment."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.positional_experiment import (
    ATOMIC_PROBES,
    analyze_latin_square_results,
    analyze_sensitivity_excluding_truncated,
    build_cyclic_latin_square,
    build_permutation_prompts,
    run_experiment,
    validate_replication_plan,
    verify_exclusive_probes,
)


def _make_synthetic_l2_summaries() -> list[dict]:
    return [
        {"node_id": "reduce_L2_0001", "source_token_weight": 100, "token_count": 50, "text": "Adelaida typhus Polenov Eye-Witness Sofya monk's bow alphaone."},
        {"node_id": "reduce_L2_0002", "source_token_weight": 100, "token_count": 50, "text": "Grand Inquisitor Snegiryov 200 roubles Markel Holy Week betatwo."},
        {"node_id": "reduce_L2_0003", "source_token_weight": 100, "token_count": 50, "text": "Cana foul odor one onion gold mines Lyagavy watch gammathree."},
        {"node_id": "reduce_L2_0004", "source_token_weight": 100, "token_count": 50, "text": "Kolya railway Kalganov Perezvon Zhutchka secret signals garden room 1,500 deltafour."},
        {"node_id": "reduce_L2_0005", "source_token_weight": 100, "token_count": 50, "text": "paper-weight apple tree shabby man hangs himself Fetyukovitch funeral hand in hand epsilonfive."},
    ]


def test_cyclic_latin_square_places_every_summary_once_per_slot() -> None:
    summaries = _make_synthetic_l2_summaries()
    latin = build_cyclic_latin_square(summaries)
    assert len(latin) == 5
    for slot_idx in range(5):
        seen_in_slot = {perm[slot_idx]["node_id"] for perm in latin}
        assert len(seen_in_slot) == 5


def test_verify_exclusive_probes_passes_on_disjoint_summaries() -> None:
    summaries = _make_synthetic_l2_summaries()
    check = verify_exclusive_probes(summaries)
    assert check["passed"] is True
    assert check["probe_count"] == len(ATOMIC_PROBES) == 15


def test_analyze_latin_square_detects_edge_bias_when_only_slot1_and_slot5_retained() -> None:
    summaries = _make_synthetic_l2_summaries()
    latin = build_cyclic_latin_square(summaries)
    runs = []
    for idx, perm in enumerate(latin):
        # Synthetic output retains ONLY Slot 1 and Slot 5 text
        content = perm[0]["text"] + " " + perm[4]["text"]
        runs.append(
            {
                "permutation_index": idx,
                "slot_order": [s["node_id"] for s in perm],
                "response": {"content": content},
            }
        )
    analysis = analyze_latin_square_results(summaries, runs)
    assert analysis["by_slot"]["slot_1"]["probe_retention_percent"] == 100.0
    assert analysis["by_slot"]["slot_5"]["probe_retention_percent"] == 100.0
    assert analysis["by_slot"]["slot_2"]["probe_retention_percent"] == 0.0
    assert analysis["by_slot"]["slot_3"]["probe_retention_percent"] == 0.0
    assert analysis["by_slot"]["slot_4"]["probe_retention_percent"] == 0.0
    assert analysis["edge_vs_middle"]["probe_retention_delta_edge_minus_middle_pp"] == 100.0


def test_run_experiment_refuses_to_overwrite_existing_artifact(tmp_path: Path) -> None:
    existing = tmp_path / "existing.json"
    existing.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_experiment(
            raw_output_path=existing,
            report_json_path=tmp_path / "r.json",
            report_csv_path=tmp_path / "r.csv",
            num_predict=1024,
        )

    existing_report = tmp_path / "existing_report.json"
    existing_report.write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_experiment(
            raw_output_path=tmp_path / "new_raw.json",
            report_json_path=existing_report,
            report_csv_path=tmp_path / "new.csv",
            num_predict=1024,
        )

    existing_csv = tmp_path / "existing_report.csv"
    existing_csv.write_text("col\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_experiment(
            raw_output_path=tmp_path / "new_raw.json",
            report_json_path=tmp_path / "new_report.json",
            report_csv_path=existing_csv,
            num_predict=1024,
        )


def test_sensitivity_analysis_excludes_truncated_perm0_and_reports_diagonal_imbalance() -> None:
    summaries = _make_synthetic_l2_summaries()
    latin = build_cyclic_latin_square(summaries)
    runs = []
    for idx, perm in enumerate(latin):
        # Synthetic test data: Perm 0 truncated (length), Perms 1..4 stop; only Slot 1 retained
        runs.append(
            {
                "permutation_index": idx,
                "slot_order": [s["node_id"] for s in perm],
                "response": {
                    "content": perm[0]["text"],
                    "done_reason": "length" if idx == 0 else "stop",
                    "prompt_eval_count": 2697,
                },
            }
        )

    sens = analyze_sensitivity_excluding_truncated(
        summaries, runs, configured_num_ctx=4096, proposed_num_predict=1024
    )
    assert sens["excluded_permutation_indices"] == [0]
    assert sens["included_permutation_indices"] == [1, 2, 3, 4]
    imbalance = sens["design_imbalance_disclosure"]
    assert imbalance["by_slot_imbalance"]["slot_1"]["n_summaries_present"] == 4
    assert imbalance["by_slot_imbalance"]["slot_1"]["missing_summary"] == ["reduce_L2_0001"]
    assert imbalance["by_slot_imbalance"]["slot_5"]["missing_summary"] == ["reduce_L2_0005"]
    assert imbalance["by_summary_imbalance"]["reduce_L2_0001"]["missing_slot"] == [1]
    assert imbalance["by_summary_imbalance"]["reduce_L2_0005"]["missing_slot"] == [5]
    budget = sens["proposed_budget_context_validation"]
    assert budget["max_total_required_tokens"] == 3721
    assert budget["min_remaining_headroom_tokens"] == 375
    assert budget["all_5_permutations_fit_num_ctx"] is True
    assert sens["analysis_excluding_truncated"]["by_slot"]["slot_1"]["probes_total"] == 12


def test_validate_replication_plan_verifies_prompt_identity_and_budget(tmp_path: Path) -> None:
    summaries = _make_synthetic_l2_summaries()
    exp_dir = tmp_path / "synthetic_exp"
    exp_dir.mkdir()
    reduce_payload = {
        "levels": [
            {"groups": []},
            {
                "groups": [
                    {
                        "node_id": s["node_id"],
                        "source_token_weight": s["source_token_weight"],
                        "summary_token_count": s["token_count"],
                        "response": {"content": s["text"]},
                    }
                    for s in summaries
                ]
            },
        ]
    }
    (exp_dir / "reduce_results.json").write_text(json.dumps(reduce_payload), encoding="utf-8")

    prompts = build_permutation_prompts(summaries)
    baseline_raw = tmp_path / "baseline_768.json"
    baseline_raw.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "permutation_index": p["permutation_index"],
                        "slot_order": p["slot_order"],
                        "prompt_sha256": p["prompt_sha256"],
                        "response": {"prompt_eval_count": 2697},
                    }
                    for p in prompts
                ]
            }
        ),
        encoding="utf-8",
    )

    plan = validate_replication_plan(
        source_exp_dir=exp_dir,
        baseline_raw_artifact=baseline_raw,
        raw_output_path=tmp_path / "p1024_raw.json",
        report_json_path=tmp_path / "p1024_report.json",
        report_csv_path=tmp_path / "p1024_report.csv",
        num_ctx=4096,
        num_predict=1024,
    )
    assert plan["passed"] is True
    assert plan["all_prompts_identical_to_original"] is True
    assert plan["all_5_permutations_fit_num_ctx"] is True

    with pytest.raises(ValueError, match="Request budget overflow"):
        validate_replication_plan(
            source_exp_dir=exp_dir,
            baseline_raw_artifact=baseline_raw,
            raw_output_path=tmp_path / "p2048_raw.json",
            report_json_path=tmp_path / "p2048_report.json",
            report_csv_path=tmp_path / "p2048_report.csv",
            num_ctx=4096,
            num_predict=2048,
        )
