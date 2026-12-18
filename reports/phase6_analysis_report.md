# NLP Project III — Phase 6 analysis, revised in Phase 7.1

**Project**: Long Document Summarization & Context Window Management  
**Target Document**: Fyodor Dostoevsky, *The Brothers Karamazov* (Constance Garnett translation, Project Gutenberg eBook #28054; `487,754` exact Qwen3 tokens)  
**Model**: `qwen3:4b-instruct-2507-q4_K_M` (`Q4_K_M`, digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`, `num_ctx=4096`, `temperature=0.1`, `seed=42`, `think=False`)  
**Machine-Readable Companion Artifacts**:
- `reports/phase6_experimental_audit.json`
- `reports/phase6_factual_retention.json` & `reports/phase6_factual_retention.csv` (Historical provisional AI-assisted 30-fact assessments, preserved untouched)
- `reports/human_factual_verification_adjudicated.csv` (90 raw human judgments + AI-assisted rubric adjudication reconciling all 30 facts)
- `reports/phase6_academic_results_summary.md` (Consolidated Phase 7.1 academic reference sheet)
- `reports/phase6_comparative_summary.csv`
- `reports/phase6_positional_experiment.json` & `reports/phase6_positional_experiment.csv` (5×5 Cyclic Latin-Square Controlled Positional Experiment, `num_predict=768`, preserved)
- `reports/phase6_positional_sensitivity_excl_perm0.json` & `reports/phase6_positional_sensitivity_excl_perm0.csv` (Sensitivity analysis excluding truncated Permutation 0)
- `reports/phase6_positional_experiment_p1024.json` & `reports/phase6_positional_experiment_p1024.csv` (Complete, untruncated 5×5 cyclic Latin-square sensitivity run, `num_predict=1024`, 5/5 `done_reason="stop"`)

> Phase 7.1 rechecked the reported tables, prompt sizes and label counts. Historical numerical artifacts and model outputs remain unchanged. [The correction record](../final_audit.md) explains differences from archived JSON. The [protocol](../EXPERIMENT_PROTOCOL.md) records the hardware, Ollama 0.40.2 and generation settings.

## 1. Experimental Integrity Audit

### 1.1 Dataset Hashes, Frozen Summaries, Model Digests, and Prompts

All five local dataset files match their Phase 2 validation manifest (`data/manifests/dataset_validation_phase2.json`) byte-for-byte:

| File | Bytes | Verified SHA-256 | Matches Phase 2 Manifest |
|---|---:|---|:---:|
| `data/raw/the_brothers_karamazov_full_book.txt` | 2,039,141 | `2e75c187cb750df3f7c910fa90970b264b9a4fee212be2a73c6bb507d9ad22fe` | Yes |
| `data/documents/the_brothers_karamazov_clean.txt` | 2,014,225 | `048b6378a9bc099d87329a10b38b1066c3d211188ebb62821b647f045a04aac5` | Yes |
| `data/documents/the_brothers_karamazov_book1.txt` | 71,131 | `132ddd42d7414d619f433483ded4b31f26d6409a204dd92c99a6c33b0a2776d2` | Yes |
| `data/references/the_brothers_karamazov_summary.txt` | 9,455 | `b74560146af0c0f5f0973c2432134919f25886a45a851f4bef3b04b8098b26f6` | Yes |
| `data/references/the_brothers_karamazov_book1_summary.txt` | 6,861 | `054d4818aea75e637e335ce48daa6d8f9b430898fec9858fff4f4adc42ad6dfa` | Yes |

All three frozen full-book summaries match across `experiments/phase5_full_book_frozen_summaries.json`, `reports/phase5_full_book_comparison.json`, and the underlying experiment JSON files:

| Method | Experiment ID | Words | Tokens | Verified Final Summary SHA-256 |
|---|---|---:|---:|---|
| `A_full_book_baseline` | `exp_baseline_full_book_ctx4096_20261211T223130Z_6295f70f` | 912 | 1,214 | `96deba4635b3cf091dad3b82c0afae64766b8e4735dec7d386dc553bc574c0a3` |
| `B_full_book_1024_balanced` | `exp_full_book_c1024_o0_20261212T164157Z_2c19c3ed` | 806 | 1,120 | `6630b32d030f63a2d2c411727b2eeed73e2923220ed40780f620f2ea1e950004` |
| `C_full_book_2560_balanced` | `exp_full_book_c2560_o0_20261212T152141Z_5c6c83fe` | 782 | 1,100 | `e013f9f8b53983629bec3261b4c6e7dbf69d7e0fea7f86a21609531ee82c966f` |

- **Model Digest Consistency**: Every full-book experiment (A, B, C, and abandoned run `76bef362`) ran on identical `qwen3:4b-instruct-2507-q4_K_M` digest `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` with `num_ctx=4096`, `temperature=0.1`, `seed=42`, `think=False`.
- **Prompt Fingerprint Consistency**: All Map-Reduce runs (including `76bef362`, `5c6c83fe`, and `2c19c3ed`) share the same `prompts_fingerprint` (`d54068dcf8aab41b77b965bce856738e7b12a238fe45f54cd328be8db6b70449`).
- A uses its own single-pass system and user templates in `src/baseline.py`. The shared digest covers Map-Reduce system prompts and derived word ranges. It does not hash each request.
- **Implementation Fingerprints**: Reflect the documented engineering decisions D-017/D-018/D-019:
  - `76bef362` (pre-D-017 failed run): `10a273307b6d6b8b1386444bf372d7e1c939b9de35ad883adbd57023b131b6e`
  - `5c6c83fe` (post-D-018 completion): `007644b828eb1f114d5e90b2d326392efb9effd1c319fd6877e09d8d61b92035`
  - `2c19c3ed` (post-D-019 completion, before the later logging fixes): `31e8f61391f358289309dd9de4c0d41f13e0dab8bd4e7202a8066265ea2ade46`

### 1.2 Complete Source Coverage and Ordered Provenance

- **Method C (`2560 + balanced`, `5c6c83fe`)**: `246/246` contiguous, non-overlapping chunks covering `1,930,329 / 1,930,329` characters (`100.0%`) and `487,754` tokens (`exact` match to whole-book tokenization). Exact ordered provenance verified at Map (`246`), Reduce L1 (`16` groups), Reduce L2 (`3` groups), and Final Reduce (`1` summary).
- **Method B (`1024 + balanced`, `2c19c3ed`)**: `566/566` contiguous, non-overlapping chunks covering `1,930,329 / 1,930,329` characters (`100.0%`). Sum of per-chunk token counts is `487,771` vs. whole-document `487,754` (`+17` tokens, `+0.0035%`, caused by BPE merges split at boundaries between chunks). Exact ordered provenance verified across Map (`566`), Reduce L1 (`33` groups), Reduce L2 (`5` groups), Reduce L3 (`1` group), and Final Reduce (`1` summary).
- **Method A (Baseline, `6295f70f`)**: Explicitly and intentionally truncated to `2,335 / 487,754` source tokens (`0.4787%` token coverage; `9,517 / 1,930,329` characters, ending on a sentence boundary at line 164 in Book I, Chapter II). `485,419` tokens (`99.52%`) intentionally omitted.

### 1.3 Adaptive Retries, Failed Attempts, Effective Budgets, and Context-Budget Compliance

Recorded full-book requests fit `num_ctx=4096`. Text token counts refer to retokenized summaries. Request totals use Ollama’s `eval_count`, which can differ by one. The full-book Final Reduce retry ceiling was 2,048 and was never used. Map retries must fit in full. Reduce retries are capped at the remaining context and require an increase over the initial budget. The historical policy changes below matter for reproduction.
- **Method A**: `2,512` prompt + `1,536` reserved = `4,048 <= 4,096` (actual used `2,512 + 1,215 = 3,727`).
- **Method C (`5c6c83fe`)**:
  - Map (`246` chunks): `245` succeeded at `256`, `1` (`chunk_0116`) retried `256 -> 384` (succeeded at `262` tokens). Max prompt `2,744`; max reserved `3,071 <= 4,096`; max actual used `2,958`.
  - Reduce L1 (`16` groups): `7` reused from pre-D-018 checkpoint (`512` effective, field absent in pre-D-018 schema), `8` succeeded at `512`, `1` (`reduce_L1_0008`, prompt `3,095`) truncated twice at `512` (once pre-D-018, once post-D-018) and retried at `768` (succeeded at `535` tokens). Max prompt `3,546`; max reserved `4,058 <= 4,096`; max actual used `3,980`.
  - Reduce L2 (`3` groups): all `3` succeeded at `512`. Max prompt `2,673`; max reserved `3,185 <= 4,096`; max actual used `3,093`.
  - Final Reduce: `1,613` prompt + `1,536` reserved = `3,149 <= 4,096`; used `1,101` generated tokens (`1,100` in text) (`0` retries).
- **Method B (`2c19c3ed`)**:
  - Map (`566` chunks): all `566` succeeded at `256` (`0` retries). Max prompt `1,212`; max reserved `1,468 <= 4,096`; max actual used `1,412`.
  - Reduce L1 (`33` groups): all `33` succeeded at `512` (`0` retries). Max prompt `3,572`; max reserved `4,084 <= 4,096`; max actual used `3,963`.
  - Reduce L2 (post-D-019, `5` groups): `4` succeeded at `512`; `1` (`reduce_L2_0005`, prompt `2,777`) retried `512 -> 768` (succeeded at `671` tokens). Max prompt `3,177 <= 3,328` (D-019 headroom enforced); max actual used `3,662`. *(Prior pre-D-019 attempt packed 4 groups with prompt `3,534`, capping retry at `562` tokens and truncating twice on `reduce_L2_0001`.)*
  - Reduce L3 (`1` group, `reduce_L3_0001`): prompt `2,717`, truncated at `512`, retried at `768`, succeeded at `548` tokens (actual used `3,266 <= 4,096`).
  - Final Reduce: `747` prompt + `1,536` reserved = `2,283 <= 4,096`; used `1,121` generated tokens (`1,120` in text) (`0` retries).

### 1.4 Why Comparison Reports Show `output_truncation_count = 0`

`reports/phase5_full_book_comparison.json` and `reports/phase5_full_book_comparison.csv` report `output_truncation_count = 0` for all three methods because **`src/metrics.py` (`_extract_experiment_record`, lines 226–233) counts `done_reason == "length"` exclusively over the final accepted stage responses** (`map_results.completed`, `reduce_results.levels[*].groups`, and `final_result.final_reduce_request`). It does **not** inspect `failed_attempts` recorded during adaptive retries (3 unique failed attempts in `5c6c83fe`, 4 unique failed attempts in `2c19c3ed`) and does **not** include separate failed runs (`76bef362`, 1 failed attempt). Thus `output_truncation_count = 0` accurately means *zero truncated outputs were accepted into the final summary pipeline*, **not** that zero output truncations occurred during execution.

### 1.5 Checkpoint Migrations, Reuse vs. Regeneration, and Audit Anomalies

1. **Abandoned Run `76bef362` (Pre-D-017)**: Generated `115` completed Map chunks + `1` failed attempt (`chunk_0116` @256) = `116` LLM calls (`251,808` prompt tokens, `20,879` generated tokens, `1,639.576s` total duration). **Zero outputs were reused**; `5c6c83fe` started fresh under D-017.
2. **Method C (`5c6c83fe`) Reuse vs. Regeneration**:
   - *Session 1* (`15:21:41Z–16:18:51Z`): Generated all `246` Map chunks (`chunk_0116` retried) and `7` L1 groups (`reduce_L1_0001..0007`), then halted on `reduce_L1_0008` pre-D-018.
   - *Session 2* (`16:33:11Z–16:41:55Z`, post-D-018): **Reused** `246/246` Map checkpoints and `7/16` L1 checkpoints (`effective_num_predict` absent in schema, confirming reuse). **Newly generated** `9` L1 groups (`reduce_L1_0008..0016`), `3` L2 groups, and `1` Final Reduce.
3. **Method B (`2c19c3ed`) Reuse vs. Regeneration**:
   - *Session 1* (`12-12T16:41:57Z–16:56:22Z`): Generated `54` Map chunks (`chunk_0001..0054`), interrupted during `chunk_0055`.
   - *Session 2* (`12-12T23:54:58Z–12-13T01:26:49Z`): **Reused** `54` Map checkpoints; **newly generated** `512` Map chunks (`chunk_0055..0566`) and `33` L1 groups; halted on L2 `reduce_L2_0001` (pre-D-019 4-group packing).
   - *Session 3* (`12-13T09:39:12Z–09:45:13Z`, post-D-019): **Reused** `566/566` Map checkpoints and `33/33` L1 checkpoints; **newly generated** `5` repacked L2 groups, `1` L3 group, and `1` Final Reduce.
4. **Two Logging/Manifest Anomalies Identified (Now Fixed in `src/map_reduce.py`)**:
   - **Duplicate `failed_attempts` entry (`ANOM-001`, fixed in code)**: `5c6c83fe/reduce_results.json` lists 4 `failed_attempts`, duplicating `chunk_0116` (`15:46:29.939930Z`) because `src/map_reduce.py` loaded `map_results.json["failed_attempts"]` and then extended with `prior_reduce["failed_attempts"]` on resume. Unique failed attempts in `5c6c83fe` = **3**. *Fix*: `src/map_reduce.py` now deduplicates `failed_attempts` on resume; historical `5c6c83fe` files remain untouched.
   - **Overwritten `created_at_utc` on resume (`ANOM-002`, fixed in code)**: Resuming `5c6c83fe` and `2c19c3ed` after manifest migration overwrote `experiment_manifest.json["created_at_utc"]` to the resume timestamp (`16:33:11Z` and `09:39:12Z`) and dropped in-file migration history. *Fix*: `src/map_reduce.py` now preserves original `created_at_utc`, appends `resume_history`, and retains `manifest_migrations`/`migration_history`/`prior_fingerprints` on resume; historical manifests remain untouched. Regression-tested in `tests/test_map_reduce.py` (`90/90` offline unit tests passing suite-wide).

### 1.6 Accepted responses and all recorded attempts

`final_result.json` includes accepted responses, including successful retries. Cumulative Ollama request duration adds each unique recorded failure once and sums `total_duration_ns` divided by one billion. Generation time uses only `eval_duration_ns`. Neither measure includes downtime. The abandoned run stays separate.

| Experiment | Scope | LLM Requests | Prompt Eval Tokens | Generated Tokens | Generation Time (s) | Total Duration (s) |
|---|---|---:|---:|---:|---:|---:|
| `A_full_book_baseline` | Accepted = recorded | 1 | 2,512 | 1,215 | 92.046 | 114.121 |
| `C_full_book_2560_balanced` | Reported (accepted only) | 266 | 592,171 | 54,097 | 3,098.906 | 3,770.936 |
| `C_full_book_2560_balanced` | Excluded unique failed attempts (3) | +3 | +8,877 | +1,280 | +86.480 | +101.580 |
| `C_full_book_2560_balanced` | **All recorded attempts** | **269** | **601,048** | **55,377** | **3,185.386** | **3,872.516** |
| `B_full_book_1024_balanced` | Reported (accepted only) | 606 | 716,401 | 112,337 | 5,569.638 | 6,392.495 |
| `B_full_book_1024_balanced` | Excluded unique failed attempts (4) | +4 | +12,562 | +2,098 | +140.819 | +149.684 |
| `B_full_book_1024_balanced` | **All recorded attempts** | **610** | **728,963** | **114,435** | **5,710.457** | **6,542.179** |
| *Prior abandoned `76bef362`* | *Preserved failed run (115 ok + 1 fail)* | *116* | *251,808* | *20,879* | *1,194.608* | *1,639.576* |

*(Note: `2c19c3ed` also had one interrupted in-flight request at `chunk_0055` during Session 1 whose server-side time was never written to disk.)*

---

## 2. Factual Information Retention (30 Source-Grounded Facts)

### 2.1 Methodology & Exact Source Token Regions

Before inspecting the Method B or Method C final summaries, 30 canonical plot facts were defined directly from `data/documents/the_brothers_karamazov_clean.txt` (`487,754` tokens) and partitioned into three equal-token thirds:
- **Beginning third (`F01–F10`)**: tokens `0 .. 162,583` (`0.00% – 33.33%`; Book I through Book V, Ch V)
- **Middle third (`F11–F20`)**: tokens `162,584 .. 325,168` (`33.33% – 66.67%`; Book V, Ch VI through Book X, Ch I)
- **Final third (`F21–F30`)**: tokens `325,169 .. 487,753` (`66.67% – 100.00%`; Book X, Ch II through Epilogue, Ch III)

Only Section 2.3 uses exclusively historical provisional AI labels. The original human layer contains 90 judgments from selected Turkish renderings. The adjudicated layer applies the recorded rubric to the original English summaries. A direct contradiction overrides all other categories. Full requires every registered detail. Partial requires a substantive correct subset. Missing indicates no substantive target detail. The coverage measure is full plus partial. Errors outside the selected details remain possible.

The CSV attributes seven corrections to individual human approval and 83 decisions to AI-assisted adjudication under general authorization. See [provenance](../final_audit.md) for the unresolved system identity, execution environment and lack of a second independent human review.

### 2.2 Regional & Overall Summary (Provisional Historical vs. Raw Human vs. AI-Assisted Adjudicated)

The table below preserves the original **provisional AI-assisted assessments** (`reports/phase6_factual_retention.csv`) and reconciles them against the **90 raw human judgments** and **AI-assisted adjudicated results** in `reports/human_factual_verification_adjudicated.csv` (`7/90` individually human-approved rubric corrections + `83/90` AI rubric adjudications under general user authorization; `10/90` labels changed relative to original provisional AI; `adjudication_status = ai_assisted_adjudicated_not_independently_human_verified`):

| Layer | Method | Beginning (10) | Middle (10) | Final (10) | Overall (`F / P / M / C`) | Full + partial |
|---|---|---:|---:|---:|---|---:|
| **Provisional AI** *(historical)* | A (Baseline) | 1/10 (10%) | 0/10 (0%) | 0/10 (0%) | `1 / 0 / 29 / 0` | 1/30 (3.3%) |
| | B (`1024 + balanced`) | 6/10 (60%) | 4/10 (40%) | 7/10 (70%) | `0 / 17 / 13 / 0` | 17/30 (56.7%) |
| | C (`2560 + balanced`) | 5/10 (50%) | 6/10 (60%) | 6/10 (60%) | `2 / 15 / 11 / 2` | 17/30 (56.7%) |
| **Raw Human** *(90 judgments)* | A (Baseline) | 1/10 (10%) | 0/10 (0%) | 1/10 (10%) | `0 / 2 / 15 / 13` | 2/30 (6.7%) |
| | B (`1024 + balanced`) | 2/10 (20%) | 7/10 (70%) | 5/10 (50%) | `6 / 8 / 6 / 10` | 14/30 (46.7%) |
| | C (`2560 + balanced`) | 3/10 (30%) | 6/10 (60%) | 5/10 (50%) | `5 / 9 / 8 / 8` | 14/30 (46.7%) |
| **AI-Assisted Adjudicated** *(current)* | **A (Baseline)** | **1/10 (10%)** | **0/10 (0%)** | **0/10 (0%)** | **`1 / 0 / 29 / 0`** | **1/30 (3.3%)** |
| | **B (`1024 + balanced`)** | **4/10 (40%)** | **4/10 (40%)** | **4/10 (40%)** | **`0 / 12 / 16 / 2`** | **12/30 (40.0%)** |
| | **C (`2560 + balanced`)** | **4/10 (40%)** | **5/10 (50%)** | **5/10 (50%)** | **`0 / 14 / 12 / 4`** | **14/30 (46.7%)** |

**Key Reconciliation Changes (10/90 Cells Changed vs. Provisional AI)**:
- **Method B (`1024`)**: `F01` (`P -> C`, Adelaïda handing Mitya to Grigory), `F08` (`P -> M`), `F22` (`P -> M`), `F25` (`P -> M`), and `F30` (`P -> C`, schoolboys misidentified as siblings). As a result, Method B's **provisional U-shaped regional pattern (`60% / 40% / 70%`) does not persist under adjudication**, flattening to **`40% / 40% / 40%`** (`12/30 = 40.0%`, `2` Contradicted).
- **Method C (`2560`)**: `F01` (`P -> M`), `F13` (`P -> C`, decay placed in Zossima's final days rather than post-mortem), `F20` (`F -> P`), `F27` (`P -> C`, threat turned into murder confession), and `F30` (`F -> P`). Method C shifts to **`40% / 50% / 50%`** (`14/30 = 46.7%`, `0` Fully retained, `4` Contradicted).
- **Method A (Baseline)**: Unchanged under adjudication (`1F / 0P / 29M / 0C`, `3.3%`).

*(Section 2.3 below preserves the original historical provisional AI table for audit traceability; see `reports/human_factual_verification_adjudicated.csv` for all 90 raw human judgments and adjudicated rationales.)*

### 2.3 Full 30-Fact Evaluation Table (Provisional, AI-Assisted)

| ID | Reg. | Tok Pos (%) | Book / Chapter | Imp. | Source-Grounded Fact | Method A | Method B (`1024`) | Method C (`2560`) |
|---|---|---:|---|---|---|---|---|---|
| F01 | Beg | 1,335 (0.27%) | Book I, Ch I | High | Adelaïda abandons Fyodor & 3-yr-old Mitya; Grigory cares for neglected Mitya | **Fully retained** | Partially retained | Partially retained |
| F02 | Beg | 3,679 (0.75%) | Book I, Ch III | High | Second wife Sofya bears Ivan & Alyosha; Alyosha becomes novice under Zossima | Missing | Partially retained | **Contradicted** *(assigns Ivan & Dmitri to Sofya)* |
| F03 | Beg | 42,073 (8.63%) | Book II, Ch VI | High | At monastery inheritance gathering, Zossima bows to the ground before Dmitri | Missing | Partially retained | Missing |
| F04 | Beg | 43,362 (8.89%) | Book II, Ch VII | Med | Zossima tells Alyosha to leave the monastery after his death and live in the world | Missing | Missing | Partially retained |
| F05 | Beg | 56,231 (11.53%) | Book III, Ch I | High | Smerdyakov is illegitimate son of Stinking Lizaveta (rumored Fyodor's), raised by Grigory/Marfa | Missing | Partially retained | Missing |
| F06 | Beg | 70,145 (14.38%) | Book III, Ch V | High | Dmitri betrothed to Katerina; spent half (1,500) of her 3,000 roubles with Grushenka in Mokroe | Missing | Missing | Partially retained |
| F07 | Beg | 83,829 (17.19%) | Book III, Ch IX | High | Fyodor & Dmitri rival for Grushenka; 3,000-rouble envelope; Dmitri beats Fyodor | Missing | Partially retained | Missing |
| F08 | Beg | 116,160 (23.82%) | Book IV, Ch V | Med | Dmitri drags Capt. Snegiryov by beard before Ilusha; Snegiryov tramples 200 roubles | Missing | Partially retained | Missing |
| F09 | Beg | 149,728 (30.70%) | Book V, Ch IV | High | In "Rebellion", Ivan cites cruelty to children and returns his "ticket" to God's harmony | Missing | Missing | Partially retained |
| F10 | Beg | 150,289 (30.81%) | Book V, Ch IV–V | High | *The Grand Inquisitor*: Christ in Seville arrested by Cardinal, answers with silent kiss | Missing | Missing | Partially retained |
| F11 | Mid | 168,030 (34.45%) | Book V, Ch VI | High | Ivan's cryptic gate talk with Smerdyakov (secret knocks, fit, advice to go to Tchermashnya) | Missing | Missing | Missing |
| F12 | Mid | 177,389 (36.37%) | Book VI, Ch I | High | Zossima recounts life (Markel, duel, visitor) and preaches active love & universal guilt | Missing | Missing | Partially retained |
| F13 | Mid | 203,806 (41.78%) | Book VII, Ch I | High | After death, Zossima's body decomposes with odor of corruption; Ferapont rebels; Alyosha shaken | Missing | Missing | Partially retained |
| F14 | Mid | 223,038 (45.73%) | Book VII, Ch IV | High | Rakitin takes Alyosha to Grushenka ("an onion"); Alyosha's vision of "Cana of Galilee" | Missing | Partially retained | Partially retained |
| F15 | Mid | 229,068 (46.96%) | Book VIII, Ch I | Med | Desperate for 3,000 roubles, Dmitri fails to raise money from Samsonov, Lyagavy, Hohlakov | Missing | Partially retained | Missing |
| F16 | Mid | 245,672 (50.37%) | Book VIII, Ch IV | High | Dmitri takes brass pestle to Fyodor's house and strikes servant Grigory fleeing over fence | Missing | Missing | Missing |
| F17 | Mid | 258,572 (53.01%) | Book VIII, Ch VI | High | Bloodstained Dmitri rushes to Mokroe where Grushenka meets Polish officer; she chooses Mitya | Missing | Missing | Missing |
| F18 | Mid | 285,601 (58.55%) | Book IX, Ch II | High | Police arrest Dmitri at Mokroe for Fyodor's murder; 3,000-rouble envelope found torn & empty | Missing | Partially retained | Partially retained |
| F19 | Mid | 301,788 (61.87%) | Book IX, Ch V | High | At interrogation, Dmitri denies parricide, claims 1,500 roubles sewn in amulet, is imprisoned | Missing | Partially retained | Partially retained |
| F20 | Mid | 313,410 (64.26%) | Book IX, Ch VIII | Med | Dmitri dreams of starving "babe" in burnt village and wakes morally transformed | Missing | Missing | **Fully retained** |
| F21 | Fin | 335,560 (68.80%) | Book X, Ch IV | Med | Kolya Krassotkin befriends Alyosha and visits dying Ilusha with the dog Perezvon | Missing | Missing | Partially retained |
| F22 | Fin | 395,234 (81.03%) | Book XI, Ch VIII | High | Smerdyakov confesses murdering Fyodor with iron paperweight & stealing 3,000 roubles for Ivan | Missing | Partially retained | Partially retained |
| F23 | Fin | 398,741 (81.75%) | Book XI, Ch IX | High | On trial eve, Ivan breaks down and hallucinates a shabby gentlemanly Devil mocking his ideas | Missing | Partially retained | Missing |
| F24 | Fin | 409,557 (83.97%) | Book XI, Ch IX | High | Alyosha informs Ivan that Smerdyakov has hanged himself, removing the exonerating witness | Missing | Partially retained | Missing |
| F25 | Fin | 415,765 (85.24%) | Book XII, Ch I | Med | At trial, prosecutor Ippolit Kirillovitch builds case; defense counsel Fetyukovitch cross-examines | Missing | Partially retained | Partially retained |
| F26 | Fin | 430,511 (88.26%) | Book XII, Ch V | High | Ivan testifies in brain fever, hands over 3,000 roubles, accuses Smerdyakov & himself, collapses | Missing | Missing | Missing |
| F27 | Fin | 432,767 (88.73%) | Book XII, Ch V | High | Katerina reverses testimony and produces Dmitri's drunken letter threatening parricide | Missing | Missing | Partially retained |
| F28 | Fin | 474,290 (97.24%) | Book XII, Ch XIV | High | Jury convicts Dmitri of parricide and robbery without extenuation (20 yrs Siberia) | Missing | Partially retained | Partially retained |
| F29 | Fin | 474,784 (97.34%) | Epilogue, Ch I | Med | Katerina reconciles with Dmitri at hospital; Ivan's plan for escape to America with Grushenka | Missing | Partially retained | **Contradicted** *(says Mitya confesses to fleeing to America)* |
| F30 | Fin | 487,492 (99.95%) | Epilogue, Ch III | High | After Ilusha's funeral, Alyosha delivers Speech at the Stone to schoolboys ("Hurrah for Karamazov!") | Missing | Partially retained | **Fully retained** |

---

## 3. Lost in the Middle Analysis

### 3.1 Regional Retention Comparison and Stage-by-Stage Fact Traces

Adjudicated beginning, middle and final percentages are **10 / 0 / 0** for A, **40 / 40 / 40** for B and **40 / 50 / 50** for C. Both pipelines recovered middle information unavailable to the explicitly truncated baseline. All 12 retained facts in B and 14 in C are partial. Neither exhibits the middle trough seen in B’s provisional labels. The baseline retained none of the 28 facts after Book I (F01 and F02 belong to Book I). This small sample cannot rule out other pretraining effects.

Tracing six selected facts through every pipeline stage pinpoints **where** information was actually lost:

| Fact (Region) | Method B (`1024 + balanced`) Stage Lineage | Method C (`2560 + balanced`) Stage Lineage | Primary Loss Mechanism |
|---|---|---|---|
| **F10** *Grand Inquisitor* (Beg, 30.8%) | Map `chunk_0181` (present) -> L1 `reduce_L1_0011` (present) -> L2 `reduce_L2_0002` (present) -> **L3 `reduce_L3_0001` (DROPPED)** -> Final (missing) | Map `chunk_0079` -> L1 `reduce_L1_0005` -> L2 `reduce_L2_0001` -> **Final (partial)** | **Hierarchical Reduce L3 compression loss** (5-to-1 bottleneck) in B |
| **F13** Zossima's odor of decay (Mid, 41.8%) | Map `chunk_0243` (present) -> L1 -> L2 `reduce_L2_0003` (*"body of the dying monk emits a foul odor"*) -> **L3 `reduce_L3_0001` (DROPPED)** -> Final (missing) | Map `chunk_0103` -> L1 `reduce_L1_0007` -> L2 `reduce_L2_0002` -> **Final (contradicted, event placed before death)** | **Hierarchical Reduce L3 compression loss** in B |
| **F16** Brass pestle / striking Grigory (Mid, 50.4%) | Map `chunk_0290` (present) -> L1 `reduce_L1_0017` (present) -> **L2 `reduce_L2_0003` (DROPPED)** -> L3 -> Final (missing) | **Map `chunk_0123` (DROPPED)** -> L1 -> L2 -> Final (missing) | **Map compression loss** in C; **Reduce L2 compression loss** in B |
| **F20** Dream of starving babe (Mid, 64.3%) | Map `chunk_0370` (present) -> **L1 `reduce_L1_0022` (DROPPED)** -> L2 -> L3 -> Final (missing) | Map `chunk_0157` -> L1 `reduce_L1_0011` -> L2 `reduce_L2_0002` -> **Final (partial)** | **Reduce L1 compression loss** in B |
| **F22** Paperweight confession (Fin, 81.0%) | Map `chunk_0458` (**INVERTED**: *"Ivan strikes Smerdyakov with a paper-weight"*) -> L1 `reduce_L1_0027` -> L2 `reduce_L2_0005` -> L3 (dropped weapon, kept suspicion) | Map `chunk_0198` (dropped paperweight) -> L1 `reduce_L1_0013` -> L2 `reduce_L2_0003` -> Final (retained Smerdyakov framing Dmitri) | **Map dialogue misattribution** in B; **Map detail compression** in C |
| **F24** Smerdyakov's suicide (Fin, 84.0%) | Map `chunk_0474` -> L1 `reduce_L1_0028` -> L2 `reduce_L2_0005` (*"hangs himself"*) -> L3 `reduce_L3_0001` -> **Final (partial)** | Map `chunk_0204` -> L1 `reduce_L1_0014` -> **L2 `reduce_L2_0003` (DROPPED)** -> Final (missing) | **Reduce L2 compression loss** in C |

### 3.2 The additional intermediate step in B

B’s first-level summaries were already complete before D-019. Reserving 768 tokens for a possible retry changed level two from four groups to five. C completed before D-019. The 3,328-token prompt limit therefore does not describe every historical group. Fourteen first-level prompts in B and six in C exceeded 3,328 while fitting their original 512-token reservation.

The five level-two outputs contain 2,468 text tokens in total. With their original labels and ordering, the actual Final Reduce template requires 107 system tokens, 2,611 user tokens and 13 formatting tokens. The hypothetical request requires **2,731 + 1,536 = 4,267 > 4,096**. It was never sent. The measured **2,717** belongs to the intermediate template (97 + 2,607 + 13). This extra level produced 548 text tokens or 348 whitespace words. Prior contribution estimates sum to 424 words. They cannot support a partition of that summary and are withdrawn. The subsequent final call took a 747-token prompt. C’s three second-level summaries fit the final template directly.

### 3.3 Interpretation of document position

The stage traces identify particular losses. They do not measure the fraction of words attributable to each input. Document thirds are defined on the source token sequence. Prompt slots in the next analysis are positions of intermediate summaries. They answer different questions.

### 3.4 Controlled cyclic Latin square

The complete sensitivity run used `num_predict=1024`. Five rotations placed each second-level summary once in every neutral slot. Other generation settings matched B. Every prompt used 2,697 tokens, leaving 375 after reserving the output limit. All five responses ended with `stop`.

The 15 source-specific lexical probes in `src/positional_experiment.py` consist of three case-insensitive regular expressions per summary. Each expression matched just its designated source among the inputs. A hit on any alternative counts once per response, even if repeated. A name or a word such as “funeral” can match despite an incorrect event. Absence of a match can also miss paraphrases. The scores cannot establish semantic correctness.

| Slot | Complete 1,024 | Original 768 | 768 excluding permutation 0 | Exclusive vocabulary recall, 1,024 / 768 |
|---|---:|---:|---:|---:|
| 1 | 14/15 | 14/15 | 11/12 | .6645 / .6645 |
| 2 | 6/15 | 6/15 | 4/12 | .2506 / .2481 |
| 3 | 4/15 | 4/15 | 3/12 | .1287 / .1287 |
| 4 | 2/15 | 2/15 | 2/12 | .0840 / .0840 |
| 5 | 2/15 | 2/15 | 0/12 | .0560 / .0560 |

The pooled edge-minus-middle difference is **100 × (16/30 − 12/45) = 26.67 percentage points** in both complete designs. Subtracting previously rounded percentages yields the archived 26.66. Slot one drives the difference. Slots four and five tie. Across slots the five sources matched 3, 5, 5, 5 and 10 probes out of 15 each. This design cannot identify attention mechanisms or the role of narrative salience.

At 768 tokens, permutation zero hit its limit. The corresponding 790-token response under the larger budget extends it by 22 tokens and adds no probe matches. The other four texts are identical across budgets. Removing permutation zero yields the imbalanced sensitivity subset above, with source i absent from slot i. This subset is descriptive. The five rotations reuse the same content.

## 4. Hallucination and Factual Error Analysis

No generated summary was modified. Below are nine concrete model-generated errors traced to their first documented pipeline stage, distinguished from source-text inconsistencies.

### 4.1 Model-Generated Errors Traced to First Observable Stage

| ID | Method | Error Type | Observed Claim in Final Summary (or Intermediate Stage) | Ground Truth in Source | First Observable Stage & Node | Propagation Mechanism |
|---|---|---|---|---|---|---|
| **E1** | A | Unsupported claim / self-contradiction | *"the nature of Adelaïda's **suicide**"* (Para 7) | Adelaïda died of typhus or starvation in a garret (correctly stated in Para 4 of A!) | **Baseline Final** (`6295f70f`) | Hallucinated in closing thematic synthesis despite raw prefix in context |
| **E2** | B | Character / perpetrator inversion | *"Ivan then strikes him [Smerdyakov] with a paper-weight, breaking his skull"* | Smerdyakov tells Ivan how *Smerdyakov* struck *Fyodor* with the iron paperweight | **Map** (`chunk_0458`) | Dialogue speaker misattribution; propagated through `reduce_L1_0027` & `reduce_L2_0005`, dropped by L3 compression |
| **E3** | C | Chronological / factual distortion | *"Mitya wrote a drunken letter **confessing to killing his father**"* | Letter was written *before* the murder, threatening to kill Fyodor if needed to repay 3,000 roubles | **Reduce L1** (`reduce_L1_0013`) | Map `chunk_0194` correctly wrote *"confession of **intent** to kill"*; L1 dropped *"intent"*, inverting chronology into Final |
| **E4** | C | Character relationship / scandal distortion | *"Grushenka claims a **secret relationship with Rakitin**, provoking outrage"* | Grushenka exposes that Rakitin is her **cousin** (kinship he tried to conceal in court) | **Map** (`chunk_0216`) -> **Reduce L1** (`reduce_L1_0015`) | Map omitted *"cousins"*, writing *"ashamed of their relationship, a secret"*; L1 compressed to *"secret relationship"* |
| **E5** | C | Character relationship error | *"second [marriage], to... Sofya... resulting in... the birth of two sons: **Ivan**... and **Dmitri**"* | Sofya's two sons are **Ivan and Alyosha**; Dmitri is Adelaïda's son | **Reduce L2** (`reduce_L2_0001`) | Compressing `reduce_L1_0001..0005` merged Adelaïda's son Dmitri into Sofya's marriage; propagated to Final |
| **E6** | C | Chronological / modality collapse | *"Mitya **confesses to fleeing to America** with Grushenka"* | Mitya has not fled; Ivan & Katerina discuss an unexecuted future escape *plan* | **Reduce L2** (`reduce_L2_0003`) | Map `chunk_0243` & L1 `reduce_L1_0016` correctly wrote *"his **plan** to flee"*; L2 dropped *"plan"*, turning future plan into past event |
| **E7** | B | Factual / chronological conflation | *"Sofya... whom he later **abandons with two sons**"* & *"violent clash... **symbolic reconciliation** when Dmitri is met with a monk's bow"* | Sofya died of illness (not abandoned); Zossima's bow preceded the violent clash and was not a reconciliation | **Reduce L1** (`reduce_L1_0003`, *"reconciliation"*) & **Reduce L2** (`reduce_L2_0001`) | Cross-book temporal compression merged Book II Ch VI and Book III Ch IX; propagated through L3 to Final |
| **E8** | C | Pronoun referent corruption | *"Fyodor... briefly stirred by the memory of **his own mother's grave**"* | Fyodor was briefly moved by *Alyosha's* visit to *Alyosha's* mother's (Sofya's) grave | **Final Reduce** (`5c6c83fe`) | Map `chunk_0006`, L1 `reduce_L1_0001`, L2 `reduce_L2_0001` all wrote *"Alyosha's visit to his mother's grave"*; Final Reduce misresolved *"his"* to Fyodor |
| **E9** | B | Entity hallucination during expansion | *"At Ilusha's funeral, Alyosha urges the boys to remain 'hand in hand,'... enduring bonds **among the siblings**"* | The boys are Ilusha's **schoolmates** (Kolya and classmates), not Karamazov siblings | **Final Reduce** (`2c19c3ed`) | Map `chunk_0566` through L3 `reduce_L3_0001` were accurate; expanding 548-token L3 summary 2× into 1,120 tokens hallucinated *"among the siblings"* |

### 4.2 Lost Uncertainties and Source Inconsistencies vs. Model Errors

- **Lost Uncertainties**: In the source novel, Smerdyakov's paternity by Fyodor is presented as local rumor rather than verified fact, and Dmitri's drunken letter is framed as ambiguous boastful rage rather than a confession. Method C's Reduce L1/L2 stages repeatedly dropped epistemic hedges (*"intent"*, *"plan"*, *"cousin"*), converting uncertainty into categorical misstatements.
- **Distinguishing Source Inconsistencies from Model Errors**: As documented in Phase 4 (`EXPERIMENT_PROTOCOL.md` Section 7), Dostoevsky's own Book I text refers to Alyosha as "twenty" in Chapter IV and "nineteen" in Chapter V. Similarly, Constance Garnett's translation uses occasional spelling shifts (`Ilusha`, `Tchermashnya`, `roubles`). Whenever both ages or Garnett spellings appear in pipeline outputs, they reflect fidelity to the source text rather than model hallucination. By contrast, Errors **E1–E9** above are demonstrably **model-generated** distortions verifiable against the source and intermediate checkpoints.

---

## 5. Final Comparative Analysis (Pilot vs. Full-Book)

### 5.1 Pilot (Book I) vs. Full-Book Comparison Table

| Dataset | Method | Cov. (%) | Chunks | Depth | Calls (all) | Cumulative seconds | Words (Ratio) | R-1 P / R / F1 | R-2 P / R / F1 | R-L P / R / F1 | Adjudicated 30-Fact Retention |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| Book I | `A_naive_truncated_baseline` | 13.99% | 1 | 0 | 1 (1) | 104.8 | 945 (0.857) | .499 / .436 / **.466** | .095 / .083 / .088 | .171 / .149 / .159 | — |
| Book I | `B1_map_reduce_1024_greedy` | 100.0% | 20 | 1 | 23 (23) | 311.0 | 793 (0.719) | .501 / .364 / .422 | .098 / .071 / .082 | .183 / .133 / .154 | — |
| Book I | `B2_map_reduce_1024_balanced` | 100.0% | 20 | 1 | 23 (23) | 339.3 | 822 (0.745) | .502 / .379 / .432 | .079 / .060 / .068 | .186 / .140 / .160 | — |
| Book I | `C_map_reduce_2560` | 100.0% | 8 | 0 | 9 (9) | 295.5 | 766 (0.694) | **.553** / .388 / .456 | **.109** / .076 / **.090** | **.203** / .142 / **.167** | — |
| Full Book | `A_full_book_baseline` | 0.48% | 1 | 0 | 1 (1) | 114.1 | 912 (0.571) | .516 / .303 / **.382** | .078 / .046 / .058 | .183 / .107 / .135 | 1F / 0P / 29M / 0C (3.3%) |
| Full Book | `B_full_book_1024_balanced` | 100.0% | 566 | 3 | 606 (610) | 6,542.2 | 806 (0.504) | .533 / .273 / .361 | .092 / .047 / .063 | .211 / .108 / **.143** | 0F / 12P / 16M / 2C (40.0%) |
| Full Book | `C_full_book_2560_balanced` | 100.0% | 246 | 2 | 266 (269) | 3,872.5 | 782 (0.489) | **.568** / .286 / .380 | **.100** / .050 / **.067** | **.212** / .107 / .142 | 0F / 14P / 12M / 4C (46.7%) |

### 5.2 Findings

The pilot C length ratio is 766/1,103 = 0.6944696, displayed as 0.694. Relative to B on the full novel, C used **55.9% fewer requests**, **40.8% lower cumulative request duration** and **51.6% fewer generated tokens**. C recorded two more partial retentions and two more contradictions. Chunk size, grouping history and intermediate depth varied together.

The prefix gave the highest ROUGE-1 F1 on both inputs. On the novel its unigram recall was .303 despite only one adjudicated retained fact. C led in unigram precision and ROUGE-2 F1, B in ROUGE-L F1. The lengths of the summaries and spelling differences such as Zossima versus Zosima may affect overlap. Public availability of the novel and references creates a possible pretraining overlap. No causal or significance claims follow from single runs.

## 6. Reproduction

Use the [isolated workflow](../README.md) for offline tests, data validation, scoring and optional future execution. Existing checkpoint fingerprints differ from the current code. Preserve every prior directory and write comparisons and frozen hashes to fresh paths. See [Phase 7.1 checks](../final_audit.md).
