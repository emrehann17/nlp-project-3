# Experimental Protocol (`EXPERIMENT_PROTOCOL.md`)

**Project**: NLP Project III — Long Document Summarization & Context Window Management
Phase 7.1 records an offline revision of the existing study. The video and submission remain pending.

## 1. Purpose

This protocol establishes the methodological and scientific integrity standards for all experiments conducted in this project. Every future phase (tokenization, chunking, baseline generation, Map-Reduce summarization, ROUGE evaluation, and Lost-in-the-Middle analysis) must comply with these rules.

## 2. Non-Negotiable Research Integrity Rules

1. **No Fabrication**: Never fabricate model outputs, metrics, timings, token counts, or experimental results.
2. **Preserve Negative Results**: Retain failed runs, OOM errors, timeouts, and negative experimental outcomes alongside successful runs.
3. **Strict Reference Isolation**: Never expose reference summaries (`data/references/`) to generation prompts, system instructions, few-shot examples, or chunking inputs. Reference content is reserved for evaluation. A client-side leakage guard checks blocked prefixes before sending prompts.
4. **Epistemic Clarity**: Explicitly distinguish between:
   - **Measured values** (e.g., SHA-256 hashes, byte/word counts, `ollama show` metadata, timed benchmark runs),
   - **Estimates** (e.g., projected full-book runtime),
   - **Assumptions** (e.g., provisional development defaults), and
   - **Unverified claims** (e.g., semantic accuracy or human authorship of external reference summaries).
5. **Parameter Transparency**: Never silently change experimental parameters (`model_tag`, `num_ctx`, `temperature`, `seed`, prompt templates, chunk budgets, or overlap). Any change creates a new recorded experimental configuration.
6. **No Silent Truncation**: Never silently truncate source documents or intermediate summaries. Truncation is permitted only when explicitly defined as part of an experimental condition (e.g., the naive truncated-document baseline) and must be logged with exact token counts.
7. **Complete Metadata Logging**: Record exact model identifiers (tag, digest, architecture, parameter count, quantization, reported maximum context length), configured `num_ctx`, generation settings, environment metadata, and dataset SHA-256 hashes for every experiment.
8. **Narrative Integrity**: Preserve original source document content and chronological/narrative ordering across all chunks and reduction stages.
9. **No Size Bias**: Do not assume that larger models (`qwen3:8b-q4_K_M`) automatically produce better summaries than smaller models (`qwen3:4b-instruct-2507-q4_K_M`). Model selection must be justified by task-specific summarization evidence.
10. **ROUGE Limitations**: Do not assume that higher ROUGE-1, ROUGE-2, or ROUGE-L scores necessarily indicate better factual accuracy, coherence, or coverage. Supplement ROUGE with qualitative and positional (beginning/middle/end) inspection.
11. **Pretraining Contamination Disclosure**: *The Brothers Karamazov* (Constance Garnett translation, Project Gutenberg) and its SparkNotes summaries are widely available public texts. Any evaluation must explicitly acknowledge the risk of pretraining data contamination in open-weight LLMs.
12. **Fixed Evaluation Criteria**: Do not alter evaluation metrics, reference texts, or scoring criteria after inspecting results merely to improve reported numbers.

## 3. Provisional Development Settings

The following defaults in `src/config.py` are **provisional development settings only** and are **not** experimentally optimized or final:

- **Model**: `qwen3:4b-instruct-2507-q4_K_M` (selected by human researcher in Phase 3; blind human quality evaluation remains incomplete)
- `num_ctx = 4096`
- `temperature = 0.1`
- `seed = 42`
- `think = False` (approved in Phase 2 for all candidate models)
- `chunk_token_budget = 2560` (primary), `1024` (alternative), `chunk_overlap = 0`
- `map_max_tokens = 256`, `intermediate_reduce_max_tokens = 512`, `final_reduce_max_tokens = 1536`

## 4. Dataset Provenance and Usage Boundaries

- **Source Novel**: Fyodor Dostoevsky, *The Brothers Karamazov* (English translation by Constance Garnett), Project Gutenberg eBook #28054 (`https://www.gutenberg.org/ebooks/28054`).
  - Raw file (`data/raw/the_brothers_karamazov_full_book.txt`) must remain untouched.
  - Cleaned full book (`data/documents/the_brothers_karamazov_clean.txt`) spans from standalone `PART I` to standalone `THE END`, inclusive.
  - Pilot document (`data/documents/the_brothers_karamazov_book1.txt`) contains Book I — *The History of a Family* (Chapters I–V).
- **Evaluation References**:
  - Full-book reference (`https://www.sparknotes.com/lit/brothersk/summary/`)
  - Book I reference (`https://www.sparknotes.com/lit/brothersk/section1/`)
  - Used for evaluation. Local text files remain excluded from Git.

## 5. Preliminary Model Measurements (Non-Benchmark)

Preliminary throughput measurements recorded prior to Phase 1 (from a short explanatory prompt, **not** a long-document summarization benchmark):

| Metric | `qwen3:8b-q4_K_M` | `qwen3:4b-instruct-2507-q4_K_M` |
|---|---:|---:|
| Generation rate | 7.27 tokens/s | 19.20 tokens/s |
| Configured context | 4096 | 4096 |
| CPU/GPU distribution | 61%/39% | 27%/73% |
| Reported working size | 6.0 GB | 3.2 GB |
| GPU memory usage | 2315 MiB | 2335 MiB |

These preliminary measurements must **not** be treated as evidence of summarization quality or long-document performance. (At Phase 1, final model selection was deferred; in Phase 3, the human researcher selected `qwen3:4b-instruct-2507-q4_K_M` per `DECISION_LOG.md` D-012, while noting that formal blind human quality scoring in `reports/phase2_human_review_anonymized.md` remains incomplete.)

## 6. Phase 2 Exact Tokenization and Controlled Benchmark Protocol

- **Exact Tokenization**: Implemented via `src/tokenizer.py` using embedded GGUF BPE arrays directly from local Ollama metadata. Verified with 27/27 exact 0-token discrepancy against Ollama `prompt_eval_count` across all three candidate models:
  - `qwen3:8b-q4_K_M` & `qwen3:4b-instruct-2507-q4_K_M` (`qwen2`, 151,936 vocab): Cleaned full novel = `487,754` tokens (`119.08×` provisional `num_ctx=4096`; `11.91×` Qwen3-8B max `40,960`; `1.86×` Qwen3-4B max `262,144`); Book I pilot = `16,666` tokens (`4.07×` `num_ctx=4096`).
  - `granite4.2:8b-q4_K_M` (`granite-docling`, 100,352 vocab): Cleaned full novel = `514,781` tokens (`125.68×` provisional `num_ctx=4096`; `3.93×` Granite max `131,072`); Book I pilot = `17,068` tokens (`4.17×` `num_ctx=4096`).
- **Controlled Benchmark**: Three deterministic, non-overlapping Book I excerpts evaluated sequentially (one model loaded at a time) after a warm-up request, with 2 repetitions per excerpt (`num_ctx=4096`, `temperature=0.1`, `seed=42`, `num_predict=384`, `think=False`).
- **Blind Human Review**: SparkNotes reference summaries are excluded from model selection. Three-way anonymized summaries (`Model Alpha`, `Model Beta`, `Model Gamma`) and unfilled scoring rubrics are recorded in `reports/phase2_human_review_anonymized.md`. Formal human assessment remains separate from automated ROUGE metrics.

## 7. Phase 4 Baseline, ROUGE Evaluation, and Pilot Comparison Protocol

- **Controlled Comparison on Book I (`qwen3:4b-instruct-2507-q4_K_M`, `num_ctx=4096`, `temperature=0.1`, `seed=42`, `think=False`, `overlap=0`)**:
  - **Method A (Naive Truncated Baseline)**: Single request on `2,332` / `16,666` tokens (`13.99%` coverage); 945 words; ROUGE-1 F1 `0.4656`, ROUGE-2 F1 `0.0881`, ROUGE-L F1 `0.1593`.
  - **Method B (`1024`-token Map-Reduce)**: 20 chunks, 20 Map + 2 Intermediate Reduce (Level 1: 18+2 chunks) + 1 Final Reduce; `100%` coverage; 793 words; ROUGE-1 F1 `0.4215`, ROUGE-2 F1 `0.0824`, ROUGE-L F1 `0.1544`.
  - **Method C (`2560`-token Map-Reduce, reused from Phase 3)**: 8 chunks, 8 Map + 0 Intermediate Reduce + 1 Final Reduce; `100%` coverage; 766 words; ROUGE-1 F1 `0.4559`, ROUGE-2 F1 `0.0898`, ROUGE-L F1 `0.1671`.
- **Known Factual Inaccuracies vs. Source Inconsistencies**:
  - *Model-generated inaccuracies* (preserved unmodified): e.g., Method C `chunk_0003` states Fyodor "divorced" Adelaïda (she died); Method A omits all of Chapters III–V due to intentional truncation; Method B's greedy 18+2 Level-1 grouping over-compressed Chapters I–IV relative to the end of Chapter V, and introduces unsupported editorializing ("physically unrefined").
  - *Source-text inconsistency*: Dostoevsky's own Book I text refers to Alyosha as "twenty" in Chapter IV and "nineteen" in Chapter V; appearance of both ages in Map/Reduce summaries reflects the source text rather than model hallucination.
- The additional balanced 1,024-token pilot (B2) produced 822 words and ROUGE-1/2/L F1 of .432/.068/.160. The pilot had no adaptive retries. C needed no intermediate groups. Its length ratio is 766/1,103 = 0.694 rounded directly to three decimals.
- References are separate SparkNotes plot and Book I chapter summaries. Individual authorship and redistribution permission remain unverified. Spelling variants and candidate length may influence overlap. The published novel and summaries may have appeared in pretraining.

## 8. Recorded settings and execution history

The [environment snapshot](data/manifests/environment_snapshot.json), tokenizer provenance, experiment manifests and request records document the following configuration. The snapshot establishes the installed version at collection time. It is not a version log for each request.

| Component | Recorded configuration |
|---|---|
| Runtime | Ollama server and CLI 0.40.2, `http://localhost:11434`, CPython 3.12.3, WSL2 Ubuntu 24.04.1 LTS |
| Hardware | AMD Ryzen 5 5600H, 11.68 GiB VM RAM, NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GiB VRAM |
| Model | `qwen3:4b-instruct-2507-q4_K_M`, GGUF Q4_K_M, 4,022,468,096 parameters, maximum 262,144 tokens |
| Digest | `0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0` |
| Stateless chat | `num_ctx=4096`, `temperature=0.1`, `seed=42`, stage-specific `num_predict`, `think=False`, `stream=False` |
| Pipeline | Zero overlap, 1,024 or 2,560 source tokens per chunk, maximum 10 intermediate levels, 600-second request timeout for main runs |
| Map-Reduce fingerprint | `d54068dcf8aab41b77b965bce856738e7b12a238fe45f54cd328be8db6b70449` |

The fingerprint in `src/prompts.py` covers the three system prompts and derived target word ranges. The separate baseline prompt in `src/baseline.py` takes raw prefix text. The CLI supplies no explicit top-p, top-k or other sampling overrides beyond the listed options. The exact runtime defaults are unspecified. Fixed seeds alone do not guarantee identical text.

| Request | Initial output tokens | Configured retry ceiling | Observed history in completed full-book runs |
|---|---:|---:|---|
| Baseline | 1,536 | None | Single call |
| Map | 256 | 384 | C retried chunk 116 successfully |
| Intermediate Reduce | 512 | 768 | C recovered L1 group 8. B failed an early capped retry at 562 and recovered L2 group 5 and L3 group 1 at a ceiling of 768 |
| Final Reduce | 1,536 | 2,048 | Neither method retried |

A length stop can trigger one retry per eligible request. Map validates the full 384-token budget. Reduce uses `min(ceiling, 4096 − formatted prompt tokens)` only when it exceeds the initial budget. Output ceilings are upper bounds. Recorded successful retry outputs need not fill them.

The default standalone strategy is greedy. The full suite balances consecutive groups by original source-token weight, trying the greedy group count and one more before falling back to greedy. D-017 introduced Map retries after the abandoned 116-call run. D-018 extended retries to Reduce during C. D-019 reserved 768 tokens while grouping intermediate summaries after B’s first level. C was already complete. B reused 33 first-level outputs and repacked them into five groups instead of four. These checkpoint histories confound chunk size with policy and depth.

The hypothetical final prompt over B’s five second-level summaries requires 2,731 + 1,536 = 4,267 tokens. The actual intermediate prompt used 2,717. Its output spans 548 tokens and 348 whitespace words. A fresh suite applies the current grouping rule from the start. See [detailed accounting](reports/phase6_analysis_report.md) for failed attempts and the absence of a timing record for an interruption.

## 9. Evaluation and reporting

Freeze each final candidate and hash its UTF-8 text before scoring. Use `rouge-score==0.1.2` with `rouge1`, `rouge2`, `rougeL`, default normalization and `use_stemmer=True`. Score each pair directly. Report precision, recall and F1 without significance claims. Calculate ratios from raw counts before rounding. Sum unique recorded `total_duration_ns` values including failed attempts within each run. Successful retries are already included in accepted totals. Keep abandoned runs separate.

The 30 compound facts span three source-token regions, ten each. Preserve provisional AI labels, original human judgments and AI-assisted adjudication separately. The 90 human judgments used selected Turkish renderings. The review of original English summaries records seven individually human-approved corrections and 83 AI-assisted rubric decisions. The adjudicator's identity and runtime are unknown. Local execution cannot be verified for this step. There was no independent human confirmation of all 83 decisions.

A contradiction with a registered detail takes priority. Otherwise classify the fact as fully retained if all registered details are correct, partially retained for a substantive correct subset, or missing if none survive. Count full plus partial as coverage. The adjudicated counts are A 1/30, B 12/30 and C 14/30. Both pipelines recovered middle facts absent from A, all partially. The [results tables](reports/phase6_academic_results_summary.md) retain every layer.

In the separate cyclic Latin square, each of five B level-two summaries occupies each slot once. Each source has three exclusive case-insensitive regex probes. Each probe receives at most one hit per response. Lexical matches cannot verify meaning. The complete 1,024-token sensitivity run ended without truncation. The earlier 768-token run cut off one response but yielded the same counts. Compute the pooled difference from 16/30 and 12/45 before rounding to 26.67 percentage points. Repeated rotations of common inputs do not identify a causal attention or salience mechanism.

See the [isolation workflow](README.md) before any future reproduction. The [review](final_audit.md) lists discrepancies with preserved historical artifacts.
