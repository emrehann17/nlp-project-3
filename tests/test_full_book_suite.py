"""Offline unit tests for src.run_full_book_suite (mocked stages, zero inference)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.run_full_book_suite import run_full_book_suite
from tests.test_tokenizer import _make_synthetic_bpe_tokenizer


def test_full_book_suite_orchestrates_and_skips_completed_on_rerun(tmp_path: Path) -> None:
    clean = tmp_path / "data/documents/the_brothers_karamazov_clean.txt"
    clean.parent.mkdir(parents=True, exist_ok=True)
    clean.write_text("PART I\n\nBook I. Test\n\nChapter I.\nOne\n\nhello world.", encoding="utf-8")

    ref = tmp_path / "data/references/the_brothers_karamazov_summary.txt"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text("Synthetic full book reference summary.", encoding="utf-8")

    tok = _make_synthetic_bpe_tokenizer()
    mock_client = MagicMock()
    out_root = tmp_path / "experiments"
    state_path = out_root / "suite_state.json"

    def fake_baseline(**kwargs):
        d = out_root / "exp_baseline_full_book_1"
        d.mkdir(parents=True, exist_ok=True)
        return {"experiment_id": d.name, "experiment_dir": str(d), "status": "completed"}

    def fake_mr(**kwargs):
        b = kwargs["cfg"].chunk_token_budget
        d = out_root / f"exp_full_book_c{b}_o0_1"
        d.mkdir(parents=True, exist_ok=True)
        return {"experiment_id": d.name, "experiment_dir": str(d), "status": "completed"}

    def fake_eval(**kwargs):
        return {"results": [{"method": m} for m, _ in kwargs["methods"]]}

    with (
        patch("src.run_full_book_suite.run_truncated_baseline", side_effect=fake_baseline) as m_base,
        patch("src.run_full_book_suite.run_map_reduce_experiment", side_effect=fake_mr) as m_mr,
        patch("src.run_full_book_suite.evaluate_pilot_comparison", side_effect=fake_eval) as m_eval,
    ):
        res1 = run_full_book_suite(
            base_dir=tmp_path,
            output_root=out_root,
            state_path=state_path,
            frozen_output=out_root / "frozen.json",
            json_output=tmp_path / "reports/out.json",
            csv_output=tmp_path / "reports/out.csv",
            model_tag="synthetic:bpe",
            tokenizer=tok,
            client=mock_client,
        )
        assert res1["status"] == "completed"
        assert m_base.call_count == 1
        assert m_mr.call_count == 2
        assert m_eval.call_count == 1

        # Re-running the exact same command skips all 3 completed generation stages!
        res2 = run_full_book_suite(
            base_dir=tmp_path,
            output_root=out_root,
            state_path=state_path,
            frozen_output=out_root / "frozen.json",
            json_output=tmp_path / "reports/out.json",
            csv_output=tmp_path / "reports/out.csv",
            model_tag="synthetic:bpe",
            tokenizer=tok,
            client=mock_client,
        )
        assert res2["status"] == "completed"
        assert m_base.call_count == 1
        assert m_mr.call_count == 2
        state = json.loads(state_path.read_text(encoding="utf-8"))
        assert state["stages"]["C_full_book_2560_balanced"]["status"] == "completed"
        assert state["stages"]["B_full_book_1024_balanced"]["status"] == "completed"
