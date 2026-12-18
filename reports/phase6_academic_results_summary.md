# Academic results · Phase 7.1

This sheet reports the archived pilot and novel runs. Phase 7.1 recomputed derived values without new inference. See the [correction record](../final_audit.md), [stage traces](phase6_analysis_report.md) and [reproduction instructions](../README.md). Historical CSV and JSON files retain their original values.

## 1. Document, Model, and Context Budget Specifications

| Parameter | Recorded value |
|---|---|
| Source Document | Fyodor Dostoevsky, *The Brothers Karamazov* (Constance Garnett translation, Project Gutenberg #28054) |
| Cleaned Full Book (`the_brothers_karamazov_clean.txt`) | `2,014,225` bytes · `487,754` exact Qwen3 tokens (`119.08×` configured `num_ctx=4096`; `1.86×` model max `262,144`) |
| Book I Pilot (`the_brothers_karamazov_book1.txt`) | `71,131` bytes · `16,666` exact Qwen3 tokens (`4.07×` configured `num_ctx=4096`) |
| Reference Summaries (Evaluation-Only, Isolated) | SparkNotes full-book (`1,598` words) and Book I (`1,103` words); never exposed to generation prompts |
| Selected Local Model (D-012) | `qwen3:4b-instruct-2507-q4_K_M` (`4.02B` params, `Q4_K_M`, digest `0edcdef34593...`, max ctx `262,144`) |
| Fixed Generation Settings | Ollama 0.40.2 on localhost, `num_ctx=4096`, `temperature=0.1`, `seed=42`, `think=False`, `stream=False`, `overlap=0` |
| Full-book stage limits | Map: `256` (retry `384`); Intermediate Reduce: `512` (retry `768`, headroom reserved via D-019); Final: `1536` (retry ceiling `2048`, unused) |
| Hardware Environment | Python 3.12.3 · WSL2 Ubuntu 24.04.1 · Ryzen 5 5600H · NVIDIA GeForce RTX 3050 Ti (4 GiB VRAM) · ~11.68 GiB VM RAM |
| Tokenizer Verification | Pure-Python GGUF BPE (`src/tokenizer.py`): `27/27` exact `0`-token discrepancy vs. Ollama `prompt_eval_count` |
| ROUGE Protocol | `rouge-score==0.1.2` (`rouge1`, `rouge2`, `rougeL`, `use_stemmer=True`), freeze-before-evaluation SHA-256 verified |

---

## 2. Pilot (Book I) vs. Full-Book Comparative Results

Calls show accepted responses followed by all recorded attempts in parentheses. Seconds measure cumulative Ollama request duration including unique recorded failures. One interrupted request has no timing record. The abandoned 116-call run took 1,639.576 recorded seconds and contributed no outputs. Ratios use unrounded whitespace word counts. The pilot used no adaptive retries. The baseline uses its own prompt, outside the shared Map-Reduce fingerprint `d54068dc…`.

| Dataset | Method | Coverage | Chunks | Reduce Depth | Calls (all) | Seconds | Words (Ratio) | R-1 P / R / F1 | R-2 F1 | R-L F1 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Book I | `A_naive_truncated_baseline` | 13.99% | 1 | 0 | 1 (1) | 104.8 s | 945 (0.857) | .499 / .436 / **.466** | .088 | .159 |
| Book I | `B1_map_reduce_1024_greedy` | 100.0% | 20 | 1 | 23 (23) | 311.0 s | 793 (0.719) | .501 / .364 / .422 | .082 | .154 |
| Book I | `B2_map_reduce_1024_balanced` | 100.0% | 20 | 1 | 23 (23) | 339.3 s | 822 (0.745) | .502 / .379 / .432 | .068 | .160 |
| Book I | `C_map_reduce_2560` | 100.0% | 8 | 0 | 9 (9) | 295.5 s | 766 (0.694) | **.553** / .388 / .456 | **.090** | **.167** |
| Full Book | `A_full_book_baseline` | 0.48% | 1 | 0 | 1 (1) | 114.1 s | 912 (0.571) | .516 / .303 / **.382** | .058 | .135 |
| Full Book | `B_full_book_1024_balanced` | 100.0% | 566 | 3 | 606 (610) | 6,542.2 s (109.0 m) | 806 (0.504) | .533 / .273 / .361 | .063 | **.143** |
| Full Book | `C_full_book_2560_balanced` | 100.0% | 246 | 2 | 266 (269) | 3,872.5 s (64.5 m) | 782 (0.489) | **.568** / .286 / .380 | **.067** | .142 |

Relative to B, C used **55.9% fewer requests**, **40.8% lower cumulative request duration** and **51.6% fewer generated tokens** (55,377 vs. 114,435). B and C balanced adjacent inputs by original source-token weight. B completed two intermediate retries, C one Map and one intermediate retry. Four recorded failures in B include a failed retry at 562 tokens. Three in C include two length cutoffs at the same node across sessions.

The D-019 policy reserved 768 tokens for intermediate retries, leaving at most 3,328 prompt tokens. C finished before this change. B reused its first level and repacked level two from four groups to five. Those five summaries required **2,731 + 1,536 = 4,267 > 4,096** for hypothetical direct final synthesis. The actual intermediate prompt used 2,717 tokens. Its 548-token output contains 348 words. The earlier allocation estimates sum to 424 words and have been withdrawn. Chunk size, grouping history and tree depth cannot be separated in this comparison.

## 3. Reconciled 30-Fact Source-Grounded Retention (Full Book)

Thirty compound facts were registered before inspecting the final B and C summaries, ten per token third. F denotes full retention, P partial retention, M missing and C contradicted. A direct conflict takes precedence. F + P measures coverage of the selected facts. It cannot establish factual accuracy. The 90 human labels used selected Turkish renderings. The English review includes seven individually human-approved corrections and 83 AI-assisted rubric decisions. The AI identity, execution environment and independent human verification of these 83 decisions remain unresolved.

| Evaluation Layer | Method | Beginning (F01–F10) | Middle (F11–F20) | Final (F21–F30) | Overall (`F / P / M / C`) | F + P |
|---|---|---:|---:|---:|---|---:|
| **Provisional AI** *(historical)* | A (Baseline) | 1/10 (10%) | 0/10 (0%) | 0/10 (0%) | `1 / 0 / 29 / 0` | 1/30 (3.3%) |
| `phase6_factual_retention.csv` | B (`1024`) | 6/10 (60%) | 4/10 (40%) | 7/10 (70%) | `0 / 17 / 13 / 0` | 17/30 (56.7%) |
| | C (`2560`) | 5/10 (50%) | 6/10 (60%) | 6/10 (60%) | `2 / 15 / 11 / 2` | 17/30 (56.7%) |
| **Raw Human** *(90 judgments)* | A (Baseline) | 1/10 (10%) | 0/10 (0%) | 1/10 (10%) | `0 / 2 / 15 / 13` | 2/30 (6.7%) |
| `human_factual_verification_adjudicated.csv` | B (`1024`) | 2/10 (20%) | 7/10 (70%) | 5/10 (50%) | `6 / 8 / 6 / 10` | 14/30 (46.7%) |
| *(from Turkish renderings; 44.4% raw agree w/ AI)* | C (`2560`) | 3/10 (30%) | 6/10 (60%) | 5/10 (50%) | `5 / 9 / 8 / 8` | 14/30 (46.7%) |
| **AI-Assisted Adjudicated** *(current)* | **A (Baseline)** | **1/10 (10%)** | **0/10 (0%)** | **0/10 (0%)** | **`1 / 0 / 29 / 0`** | **1/30 (3.3%)** |
| `human_factual_verification_adjudicated.csv` | **B (`1024`)** | **4/10 (40%)** | **4/10 (40%)** | **4/10 (40%)** | **`0 / 12 / 16 / 2`** | **12/30 (40.0%)** |
| *(7 human-approved + 83 AI rubric; 88.9% agree w/ AI)* | **C (`2560`)** | **4/10 (40%)** | **5/10 (50%)** | **5/10 (50%)** | **`0 / 14 / 12 / 4`** | **14/30 (46.7%)** |

Both pipelines mitigated middle-document loss relative to the truncated prefix. B recovered parts of four middle facts and C five, versus zero for A. B’s provisional U-shaped pattern disappeared. B retained 12 facts partially and C 14 partially, with zero fully retained facts in either. Their respective contradiction counts were two and four. A retained none of the 28 facts after Book I. F01 and F02 both belong to Book I.

The highest novel ROUGE-1 F1 (A, .382) coincided with only one retained fact. C led on ROUGE-2 F1 and B on ROUGE-L F1. Candidate length and transliteration may affect overlap. A single fixed-seed run per configuration cannot establish a cause.

## 4. Controlled 5×5 Cyclic Latin-Square Positional Experiment

The complete, untruncated 1,024-token sensitivity run placed each of B’s five level-two summaries in each neutral slot once. All five prompts used 2,697 tokens. Three case-insensitive regex probes per summary matched only that input among the five. Any matching alternative in the response scored one hit per probe. These source-specific lexical probes cannot establish semantic correctness.

| Prompt Slot | `num_predict=768` (Perm 0 `length`) | Perm 1–4 Only (`stop`, Imbalanced) | `num_predict=1024` (5/5 `stop`, Balanced) | `1024` Mean Excl. Vocab Recall |
|---|---:|---:|---:|---:|
| **Slot 1** | 14/15 (93.33%) | 11/12 (91.67%) | **14/15 (93.33%)** | **0.6645** |
| **Slot 2** | 6/15 (40.00%) | 4/12 (33.33%) | **6/15 (40.00%)** | 0.2506 *(768: 0.2481)* |
| **Slot 3** | 4/15 (26.67%) | 3/12 (25.00%) | **4/15 (26.67%)** | 0.1287 |
| **Slot 4** | 2/15 (13.33%) | 2/12 (16.67%) | **2/15 (13.33%)** | 0.0840 |
| **Slot 5** | 2/15 (13.33%) | 0/12 (0.00%) | **2/15 (13.33%)** | 0.0560 |

- **By Source Summary (`768` and `1024` identical probe retention)**: `reduce_L2_0001` = `3/15` (`20.00%`), `reduce_L2_0002` = `5/15` (`33.33%`), `reduce_L2_0003` = `5/15` (`33.33%`), `reduce_L2_0004` = `5/15` (`33.33%`), `reduce_L2_0005` = `10/15` (`66.67%`, retaining `2/3` probes in every slot).
- **Sensitivity run (`1024`)**: All five responses ended without truncation (`done_reason="stop"`); Perm 0 finished at `790` tokens as an exact prefix extension of the `768`-token output, and Perms 1–4 were character-for-character identical.

---

The edge-minus-middle contrast for each balanced run is **100 × (16/30 − 12/45) = 26.67 percentage points**. The first slot drives the contrast. Slot five ties slot four. The earlier 768-token run cut off permutation zero. The extension contributed no additional probe hits. Dropping that permutation leaves four observations per slot with different source omissions. These results describe order sensitivity during one intermediate step, distinct from retention by document third.

## 5. Limits

The design covers one novel and one selected quantized model. Neither attention mechanisms nor narrative salience were isolated. The novel and SparkNotes pages may have appeared in pretraining. Individual reference authorship has not been independently verified. The separate blinded model comparison is unfinished.
