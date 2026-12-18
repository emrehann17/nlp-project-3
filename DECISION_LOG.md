# Decision Log (`DECISION_LOG.md`)

This log records actual project decisions made through Phase 7.1 and open questions that remain unresolved. It intentionally excludes speculative findings or unexecuted experimental results.

## Recorded Decisions (Phase 1 & Phase 2)

### D-001: Local-Only Ollama Inference Enforcement
- **Status**: Adopted (Project Requirement)
- **Decision**: Restrict `ExperimentConfig.ollama_endpoint` validation in `src/config.py` to local loopback hosts (`localhost`, `127.0.0.1`, `::1`).
- **Rationale**: Enforces the project requirement to use local open-source LLMs via Ollama exclusively and prevents accidental calls to cloud inference APIs.

### D-002: Strict Separation of Generation Inputs and Evaluation References
- **Status**: Adopted
- **Decision**: Separate dataset paths into `GenerationInputPaths` and `EvaluationReferencePaths` within `DatasetRegistry` (`src/config.py`).
- **Rationale**: Prevents accidental leakage of human-written reference summaries into generation prompts or chunking pipelines.

### D-003: Standard Library Implementation for Phase 1
- **Status**: Adopted
- **Decision**: Implement `src/config.py`, `src/environment.py`, and `src/validate_dataset.py` using only the Python 3.12 standard library (with `pytest` only for testing).
- **Rationale**: Minimizes dependency surface area, avoids unnecessary frameworks, and keeps Phase 1 infrastructure lightweight and reproducible.

### D-004: Provisional Development Defaults
- **Status**: Provisional (Not Final)
- **Decision**: Use `num_ctx=4096`, `temperature=0.1`, and `seed=42` as provisional development defaults in `src/config.py`, explicitly labeled via `settings_status="provisional_development_defaults"`.
- **Rationale**: Provides deterministic baseline configuration validation without misrepresenting untested defaults as experimentally optimized parameters.

### D-005: Conservative Git Exclusion Policy for Dataset Files
- **Status**: Adopted
- **Decision**: Exclude `data/raw/*`, `data/documents/*`, `data/references/*`, and `experiments/*` in `.gitignore`, while allowing `data/manifests/` JSON manifests to be tracked.
- **Rationale**: SparkNotes redistribution permissions have not been established, and keeping raw/derived texts excluded until publication review avoids copyright issues while preserving reproducibility metadata.

### D-006: Standardized Lowercase Reference Filename (Approved in Phase 2)
- **Status**: Adopted
- **Observation**: The initial Phase 1 specification listed `data/references/The_brothers_karamazov_summary.txt`, whereas the actual file on the case-sensitive WSL2 filesystem is `data/references/the_brothers_karamazov_summary.txt`.
- **Decision**: Approved by the human researcher in Phase 2 to standardize documentation and configuration on the existing lowercase filename `the_brothers_karamazov_summary.txt` without modifying any dataset file.

### D-007: Preserve Inline Footnote Markers `[1]`–`[9]` as Warnings (Approved in Phase 2)
- **Status**: Adopted
- **Decision**: Preserve the nine inline footnote markers `[1]`–`[9]` in `data/documents/the_brothers_karamazov_clean.txt` without altering the file. Classify inline footnote markers as validation **warnings** in `src/validate_dataset.py`, while continuing to treat Gutenberg metadata headers, table of contents, appended footnote sections, and license sections as **failures**. Preserve the original Phase 1 validation manifest (`data/manifests/dataset_validation.json`) and record the updated validation result in `data/manifests/dataset_validation_phase2.json`.

### D-008: Disable Qwen3 Thinking Mode for Both Candidates (Approved in Phase 2)
- **Status**: Adopted
- **Decision**: Explicitly set `think=False` for both `qwen3:8b-q4_K_M` and `qwen3:4b-instruct-2507-q4_K_M` in `src/config.py` and `src/ollama_client.py`.
- **Rationale**: Prevents unbudgeted thinking tokens from consuming `num_ctx` and ensures clean summary output without `<think>` trace leakage. Verified across the 12 Qwen Phase 2 benchmark requests (zero thinking warnings).

### D-009: Retain `num_ctx=4096` as Provisional Development Setting (Approved in Phase 2)
- **Status**: Provisional (Not Final)
- **Decision**: Retain `num_ctx=4096` as the provisional development context window for Phase 2 benchmarking and context analysis.

### D-010: Exact Pure-Python GGUF BPE Tokenizer from Local Ollama Metadata
- **Status**: Adopted
- **Decision**: Implement `src/tokenizer.py` directly from the embedded GGUF vocabulary, BPE merges, token types, and chat templates exposed by local Ollama `/api/show` (`verbose: true`), using only the Python standard library. Supports both `qwen2` (Qwen3) and `granite-docling` (IBM Granite 4.2) pre-tokenizers and their respective chat templates.
- **Verification**: Cross-checked against Ollama's `prompt_eval_count` across all 3 candidate models (9 bounded cross-check prompts + 18 controlled benchmark requests = 27/27 exact 0-token discrepancy).

### D-011: Inclusion of `granite4.2:8b-q4_K_M` as Third Candidate Model (Phase 2)
- **Status**: Adopted
- **Decision**: Added `granite4.2:8b-q4_K_M` (8.8B, Q4_K_M, 131,072 max context, 100,352-token Granite GGUF BPE tokenizer) to the Phase 2 tokenization report, controlled benchmark (using the exact same 3 Book I excerpts and generation settings), and 3-way blinded human review (`Model Alpha`, `Model Beta`, `Model Gamma`). All Granite benchmark outputs, including its 4/6 `num_predict=384` truncated outputs, are preserved.

### D-012: Final Model Selection — `qwen3:4b-instruct-2507-q4_K_M` (Phase 3)
- **Status**: Adopted (Human Researcher Decision)
- **Model Metadata**: `qwen3:4b-instruct-2507-q4_K_M`, 4,022,468,096 parameters, `Q4_K_M`, digest prefix `0edcdef34593`, reported max context `262,144` tokens (cleaned full novel: `487,754` tokens; Book I pilot: `16,666` tokens).
- **Rationale**: Selected by the human researcher based on the Phase 2 controlled 3-model benchmark (Qwen3 4B, Qwen3 8B, IBM Granite 4.2 8B): Qwen3 4B achieved approximately 3× the generation speed of Qwen3 8B (18.06 vs. 5.93 tok/s) and completed all 6/6 measured requests cleanly without output truncation (unlike Granite 4.2 8B, which hit `num_predict=384` on 4/6 requests).
- **Epistemic Qualification**: Formal blind human quality evaluation in `reports/phase2_human_review_anonymized.md` remains incomplete; this decision does **not** claim that human evaluation established quality superiority.

### D-013: Phase 3 Semantic Chunking and Hierarchical Map-Reduce Design
- **Status**: Adopted (Provisional Development Settings)
- **Decision**: Implemented `src/chunking.py` (exact span-preserving semantic chunking recognizing Part/Book/Chapter/Epilogue headings, blank-line paragraph boundaries for Gutenberg line wrapping, and sentence/token fallbacks), `src/prompts.py` (distinct Map, intermediate Reduce, and final Reduce prompts), and `src/map_reduce.py` (hierarchical Reduce with provenance tracking, non-progress guards, checkpointing, and fingerprint-verified resumption).
- **Provisional Parameters**: `num_ctx=4096`, `temperature=0.1`, `seed=42`, `think=False`, primary chunk budget `2560` (alternative `1024`), `overlap=0`, Map `256` tokens, Intermediate Reduce `512` tokens, Final pilot summary `1536` tokens.

### D-014: Phase 4 Naive Truncated Baseline & ROUGE Evaluation Protocol
- **Status**: Adopted
- **Baseline Design (`src/baseline.py`)**: Single-pass deterministic contiguous prefix selected via exact `qwen3:4b-instruct-2507-q4_K_M` GGUF tokenizer, preferring a complete sentence boundary within `num_ctx=4096` with `final_max_tokens=1536` reserved (`2,332` / `16,666` Book I tokens = `13.99%` coverage, `14,334` tokens intentionally omitted). Explicitly logged as intentional truncation, not attention-related Lost in the Middle.
- **ROUGE Implementation (`src/metrics.py`)**: Installed `rouge-score==0.1.2` strictly inside the project-local `.venv`. Fixed prior to inspecting scores: `rouge1`, `rouge2`, and standard `rougeL` (not `rougeLsum`), `use_stemmer=True`, default lowercase alphanumeric tokenization, direct single-summary scoring, original candidate/reference texts preserved unmodified, reference text excluded from public reports.
- **Method C Reuse**: Verified 15/15 cryptographic equivalence checks (`source_sha256`, `model_digest`, `prompts_fingerprint`, `implementation_fingerprint`, and all generation settings) for Phase 3 experiment `exp_book1_c2560_o0_20261211T213553Z_89ed2b3c` and reused it as Method C (generated in Phase 3 prior to ROUGE evaluation).
- **Freeze-Before-Evaluation**: All three summaries were frozen and SHA-256 hashed in `experiments/phase4_frozen_summaries.json` before reading the SparkNotes reference summary; no parameters were tuned after observing ROUGE scores.

### D-015: Balanced Hierarchical Reduce Strategy Added Alongside Greedy (`src/map_reduce.py`)
- **Status**: Adopted
- **Observation**: In the Phase 4 `1024`-token Book I pilot (`exp_book1_c1024_o0_20261211T215159Z_7b215c1b`), left-to-right greedy grouping packed 20 Map summaries into `18` chunks (Group 1) and `2` chunks (Group 2), over-compressing the first 90% of Book I relative to the final 10%.
- **Decision**: Preserved the original `greedy` strategy (`--reduce-grouping greedy`, default) and added a `balanced` contiguous k-way grouping strategy (`--reduce-grouping balanced`) that balances groups by **represented original source token weight** (`source_token_weight`) while strictly enforcing the complete formatted Intermediate Reduce context budget. Recorded in `MapReduceRunConfig` and experiment fingerprints.

### D-016: Approved Full-Book Experiment Plan & Per-Group Reduce Checkpointing
- **Status**: Adopted (Human Researcher Approved)
- **Decision**: Keep generation budgets unchanged (`map=256`, `intermediate_reduce=512`, `final_reduce=1536`, `num_ctx=4096`, `temperature=0.1`, `seed=42`, `think=False`, `overlap=0`) and fail-stop truncation policy for full-book runs (`full_book` naive baseline, `2560 + balanced`, `1024 + balanced`). Added per-group Intermediate Reduce checkpointing and resume support in `src/map_reduce.py` so interruptions mid-level lose at most one group.

### D-017: Adaptive One-Time Map Output Budget Retry (`256 -> 384`)
- **Status**: Adopted (Human Researcher Approved)
- **Observation**: During the initial full-book `2560 + balanced` run (`exp_full_book_c2560_o0_20261211T223330Z_76bef362`), `chunk_0001..chunk_0115` completed cleanly (mean `179.3`, max `223` tokens), while `chunk_0116` (`Book VIII, Chapter I`) hit `done_reason="length"` at `256` tokens right before finishing its final sentence.
- **Decision**: Preserve `exp_full_book_c2560_o0_20261211T223330Z_76bef362` untouched as a recorded failed run. Add an explicit adaptive retry (`--map-retry-max-tokens 384`) to `src/map_reduce.py` and `src/run_full_book_suite.py`: initial Map requests remain at `256` tokens; if a chunk hits `done_reason="length"`, log the truncated attempt in `failed_attempts` and retry ONCE at `384` tokens (with strict context-budget validation). If the retry still truncates or fails, log and halt immediately.

### D-018: Adaptive One-Time Retry Extended to Intermediate & Final Reduce (`512 -> 768`, `1536 -> 2048`)
- **Status**: Adopted
- **Observation**: In `exp_full_book_c2560_o0_20261212T152141Z_5c6c83fe`, all `246/246` Map chunks and `7/16` Level-1 Intermediate Reduce groups completed cleanly, while `reduce_L1_0008` (`prompt=3095`) hit `done_reason="length"` at `512` tokens (with `1,001` tokens headroom under `num_ctx=4096`).
- **Decision**: Extend the identical adaptive one-time retry mechanism to Intermediate Reduce (`512 -> min(768, num_ctx - prompt_tokens)`) and Final Reduce (`1536 -> min(2048, num_ctx - prompt_tokens)`), preserving every truncated initial attempt in `failed_attempts` and halting if the retry also truncates.

### D-019: Reserve Adaptive Retry Headroom During Intermediate Reduce Grouping
- **Status**: Adopted (Human Researcher Approved)
- **Observation**: In `exp_full_book_c1024_o0_20261212T164157Z_2c19c3ed`, after completing all `566/566` Map chunks and `33/33` Level-1 Reduce groups (`12,661` tokens), Level-2 packed into 4 groups (`T_prompt=3,534`), squeezing `min(768, 4096 - 3534)` down to `562` tokens and causing `reduce_L2_0001` to truncate again on retry.
- **Decision**: Keep `num_ctx=4096` fixed. When `intermediate_reduce_retry_max_tokens` (`768`) is enabled, reserve `768` tokens during Intermediate Reduce grouping (`T_prompt <= 3,328`) so adaptive retries always have full `768`-token headroom. Migrate `2c19c3ed`'s manifest explicitly (preserving prior fingerprints) to resume cleanly from Level 2.

### D-020: Phase 6 Experimental Audit, Anomaly Fixes (`ANOM-001`/`ANOM-002`), and 5×5 Latin-Square Positional Experiment
- **Status**: Adopted (Phase 6, Human Researcher Approved)
- **Decision**:
  1. Define and lock 30 source-grounded facts (10 per exact source token third) prior to inspecting Method B/C final summaries; preserve all historical artifacts untouched and label AI-assisted retention assessments as provisional.
  2. Fix `ANOM-001` (deduplicate `failed_attempts` across `map_results.json` and `reduce_results.json` on resume) and `ANOM-002` (preserve original `created_at_utc`, append `resume_history`, and retain `manifest_migrations`/`migration_history`/`prior_fingerprints` on resume) in `src/map_reduce.py` with regression tests (`90/90` passing including positional experiment tests), leaving historical experiment directories untouched.
  3. Execute a controlled **5×5 Cyclic Latin-Square** positional experiment (`src/positional_experiment.py`, `num_predict=768`, `experiments/exp_positional_latin5_2c19c3ed_L2.json`, `reports/phase6_positional_experiment.json`) tracking all 5 Level-2 summaries from `2c19c3ed` with 15 source-specific lexical probes and neutral slot labels (`slot_01..slot_05`). Observed pattern: monotonic decay from Slot 1 (`93.33%`, vocab `0.6645`) to Slot 5 (`13.33%`, vocab `0.0560`) and higher cross-slot retention for `L2_5` (`66.67%`) than `L2_1` (`20.00%`). Because Permutation 0 hit `done_reason="length"` at `768` tokens, a separate sensitivity analysis excluding Permutation 0 (`reports/phase6_positional_sensitivity_excl_perm0.json`, explicitly reporting the resulting diagonal imbalance) was recorded, and a second uniform `num_predict=1024` sensitivity run (`2,697 + 1,024 = 3,721 <= 4,096`, `375` tokens headroom) was completed separately (`experiments/exp_positional_latin5_2c19c3ed_L2_p1024.json`, `reports/phase6_positional_experiment_p1024.json`, `.csv`), preserving all `768`-token artifacts untouched. All `5/5` responses completed cleanly (`done_reason="stop"`; Perm 0 finished at `790` tokens as an exact prefix extension of the `768`-token output, and Perms 1–4 were character-for-character identical), producing **identical aggregate probe retention rates across all five slots** (`93.33%, 40.00%, 26.67%, 13.33%, 13.33%`) and all five source summaries (`20.00%, 33.33%, 33.33%, 33.33%, 66.67%`; Slot 2 exclusive vocab recall shifted by `+0.0025`). Claims regarding primacy bias, possible content-salience effects, and *Lost in the Middle* remain explicitly qualified without claiming proven causality.

### D-021: Phase 7 Adjudicated Factual Reconciliation, Final 4-Page Academic Report (`report.pdf`), and `final_audit.md`
- **Status**: Adopted (Phase 7)
- **Decision**:
  1. Reconcile the 30-fact evaluation directly from `reports/human_factual_verification_adjudicated.csv` while preserving historical provisional AI assessments (`reports/phase6_factual_retention.csv`/`.json`) untouched. Explicitly distinguish all three layers:
     - *Provisional AI (historical)*: Method A `1/30` (`3.3%`, `10/0/0%`), Method B `17/30` (`56.7%`, `60/40/70%`, `0C`), Method C `17/30` (`56.7%`, `50/60/60%`, `2C`).
     - *Raw Human (90 judgments from Turkish renderings)*: Method A `2/30` (`6.7%`, `13C`), Method B `14/30` (`46.7%`, `20/70/50%`, `10C`), Method C `14/30` (`46.7%`, `30/60/50%`, `8C`); raw agreement with original AI `40/90` (`44.4%`).
     - *AI-Assisted Adjudicated (`7` individually human-approved + `83` AI rubric adjudications under general user authorization on original English summaries; `80/90 = 88.9%` agreement with original AI)*: Method A `1/30` (`3.3%`, `1F/0P/29M/0C`, `10/0/0%`), Method B `12/30` (`40.0%`, `0F/12P/16M/2C`, **flat `40/40/40%`** — no U-shaped curve), Method C `14/30` (`46.7%`, `0F/14P/12M/4C`, `40/50/50%`).
  2. Document the **D-019 grouping-policy confound** explicitly (Method B's extra Level-3 bottleneck was co-determined by D-019's `768`-token headroom reservation, not chunk size `1024` alone) and remove unsupported causal claims about summary length, ROUGE, chunk size, and attention mechanisms.
  3. Generate the final strictly 4-page English academic report (`report.pdf`, including references, no appendix) and complete `final_audit.md` with visual/page verification.

### D-022 · Phase 7.1 academic revision and reproducibility review

The review uses saved outputs, offline arithmetic, source inspection and local GGUF tokenization. No new inference or experiments were authorized or performed. All historical labels, experimental JSON and CSV files, checkpoints and frozen summaries are preserved. Corrections apply to the current narrative and regenerated PDF.

1. Use 2,731 + 1,536 = 4,267 for the hypothetical final request and 2,717 for the actual intermediate prompt. Withdraw allocation estimates totaling 424 words for a 348-word output.
2. Report cumulative Ollama request duration including unique recorded failures. C used 55.9% fewer requests, 40.8% lower cumulative request duration and 51.6% fewer generated tokens relative to B. An interruption has no recorded duration.
3. Round raw ratios only at display time. Book I C gives 0.694. Pooled edge minus middle gives 26.67 percentage points. A retained zero of 28 post-Book-I facts. The baseline has its own prompt.
4. Distinguish the complete 1,024-token positional sensitivity run from the earlier 768-token run. Regex matches measure lexical presence. Document-level middle retention increased from zero to four and five partial facts. No selected fact was fully retained by B or C.
5. Separate clean reproduction from historical checkpoint replay. Preserve the policy-change history, record the unused final retry ceiling of 2,048 and keep new output paths isolated. See the [protocol](EXPERIMENT_PROTOCOL.md) and [corrections](final_audit.md).
6. Keep editable English report source in `docs/build_report.py`. The four-page limit includes references. Submission and video preparation remain outside this revision.

## Unresolved Questions (Deferred to Later Phases)

### Q-001: Independent Second-Pass Human Audit of Adjudicated Labels & Phase 2 Blinded Review
- **Status**: Open (Documented Limitation). The 90 raw human factual judgments and AI-assisted rubric adjudications are complete in `reports/human_factual_verification_adjudicated.csv` (`status: ai_assisted_adjudicated_not_independently_human_verified`), and no additional human evaluation is requested for Phase 7. Both the absence of an independent second-pass human audit of the 83 AI-adjudicated cells and the unfilled Phase 2 blinded review rubric (`reports/phase2_human_review_anonymized.md`) are transparently disclosed in `report.pdf` and `final_audit.md`.

### Q-002: Dataset Publication / Redistribution Policy
- **Status**: Unresolved. Before any public repository release, review whether Project Gutenberg texts (with full license attribution) can be included while keeping SparkNotes summaries permanently excluded.


### Q-003 · AI-assisted adjudication provenance

The CSV records the scoring rubric, languages, human approvals and rationales. It does not identify the AI model, provider, runtime or host. The generation manifests establish the summarization environment only. Review this gap before asserting compliance with the local-only requirement for adjudication.
