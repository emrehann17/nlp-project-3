# Phase 7.1 · Final academic and reproducibility review

**18 December 2026 · Emrehan Metin · NLP Project III**

This review supersedes the Phase 7 numerical and submission verdicts. The [revised paper](report.pdf) and [editable source](docs/build_report.py) describe the existing experiments. No new inference, experimental conditions, human ratings or adjudications were introduced. No data, historical experiment outputs or model installations were changed. No publication or submission was performed.

## 1. Corrections and independent checks

| Item | Evidence and current interpretation |
|---|---|
| Full text and pilot | Recounted with the local GGUF vocabulary and merge rules using the project's tokenizer. The novel has 487,754 tokens and Book I has 16,666. All five raw file digests match the Phase 2 validation manifest. All seven candidate hashes match their frozen records. |
| Final prompt | Reconstructed the ordered five B level-two inputs using their node labels and original text. Verified the local vocabulary and merge hashes against tokenizer provenance. The final system, user and template counts are 107 + 2,611 + 13 = 2,731. The hypothetical budget is **2,731 + 1,536 = 4,267 > 4,096**. No such request was sent. |
| Intermediate prompt | The 2,717 tokens in B’s recorded third-level request are 97 + 2,607 + 13 for the intermediate template. The archived Phase 6 audit narrative incorrectly applied this count to the final template. The extra step was still required. |
| Word attribution | The third-level output has 548 text tokens and 348 whitespace words. Estimated contributions summed to 424 words. The unsupported allocation percentages have been removed. |
| Edge minus middle | Pooled raw matches give **100 × (16/30 − 12/45) = 26.67 percentage points** at both budgets. The preserved JSON and current analysis function subtract rounded 53.33 and 26.67, giving 26.66. The report uses the raw fractions without changing the experiment code. |
| Book I C length | **766/1,103 = 0.6944696…**, or **0.694** at three decimals. The historical CSV retains 0.6945 at four decimals. Rounding that value again led to the earlier discrepancy. |
| Baseline denominator | F01 and F02 are in Book I. The adjudicated baseline retained one of these and **0 of 28** later facts. Its 29 missing facts include F02. This result alone cannot rule out pretraining overlap. |
| Prompt provenance | Recomputing the Map-Reduce system prompt and target-range fingerprint gave `d54068dcf8aab41b77b965bce856738e7b12a238fe45f54cd328be8db6b70449`. A has separate baseline templates. No equivalent baseline fingerprint is claimed. |
| ROUGE | All 63 precision, recall and F1 scores matched the Phase 4 four-way and Phase 5 three-way JSON comparisons and the Phase 6 CSV at six decimals. Verification scored the seven frozen candidate texts against their respective local references with stemming and standard ROUGE-L. |

## 2. Calls, costs and grouping

The [stage analysis](reports/phase6_analysis_report.md) separates accepted calls, failures, checkpoint reuse and the abandoned run. The [protocol](EXPERIMENT_PROTOCOL.md) records the model, software, hardware, exact generation options and retry policy. The snapshot reports Ollama 0.40.2, CPython 3.12.3 and the local Qwen3 4B Q4_K_M artifact.

| Novel | Accepted | Unique failures | Recorded calls | Prompt tokens | Generated tokens | Cumulative Ollama request duration |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 0 | 1 | 2,512 | 1,215 | 114.121 s |
| B | 606 | 4 | 610 | 728,963 | 114,435 | 6,542.179 s |
| C | 266 | 3 | 269 | 601,048 | 55,377 | 3,872.516 s |

Recomputed by summing each response’s `total_duration_ns` and including unique recorded failures. Repeated records of C’s Map failure share a timestamp and response and count once. Accepted totals already include successful retries. B’s interrupted request at chunk 55 has no recorded duration. Pauses between sessions are excluded. The abandoned run `76bef362` had 115 successes and one failure, 1,639.576 s and zero reused outputs.

Using 100 × (1 − C/B) before rounding gives **55.9% fewer requests**, **40.8% lower cumulative request duration** and **51.6% fewer generated tokens** for C.

- B’s first level preceded D-019. A 3,534-token second-level prompt left only 562 tokens for a retry, which also stopped at its limit. Reserving 768 tokens then repacked the same 33 inputs into five groups instead of four. B succeeded on two subsequent retries at a ceiling of 768.
- C completed before D-019. Its successful retries used ceilings of 384 for Map and 768 for intermediate Reduce. Neither final call used the configured 2,048-token retry. The effective ceiling for Reduce is limited by the remaining context.
- Current source has implementation fingerprint `c5c58b0d19ddefbe0f1150c5e396fb31b2566fc62bb30fab0de87f398a5c5abe` after the logging fixes. Historical fingerprints differ. Fresh runs apply the new grouping rule from the start. Chunk size, depth and policy varied together.

## 3. Provenance and evaluation

The [three-layer table](reports/phase6_academic_results_summary.md) was checked against both the historical provisional file and the [adjudicated CSV](reports/human_factual_verification_adjudicated.csv). No label was revised. The 90 original human judgments used selected Turkish renderings. The CSV describes review of the original English summaries against unchanged compound facts. Its scope field states “no new inference” for that review. That field alone cannot identify the AI or establish its execution environment.

The `adjudication_rubric` field assigns priority to direct contradictions, requires every registered detail for full retention, credits substantive correct subsets as partial and treats absent details as missing. Review notes, reasons, changes and provenance are recorded per method and fact. Seven cells have individual human approval (A F02/F26, B F08/F12/F22/F28, C F10). The remaining 83 are marked as AI-assisted rubric decisions under general authorization. Those categories describe the same 90 cells.

**Unresolved for researcher review.** The CSV, decision log, protocol, provisional assessments and available experiment records do not identify the adjudicator’s model, provider, runtime, host, exact prompt or a trace linking the judgments to an Ollama call. The local generation manifests cannot establish local adjudication. Neither local nor remote execution should be inferred. No independent human review confirmed all 83 AI decisions. The separate blinded model-quality rubric is unfilled.

Original human and provisional AI labels agree in 40/90 cells. Adjudication changed 48/90 original human labels and 41/90 intermediate effective labels. It agrees with 80/90 provisional labels. These are agreement counts, with no independent gold standard. The ten changes from the provisional layer were B F01, F08, F22, F25 and F30 and C F01, F13, F20, F27 and F30. The [detailed analysis](reports/phase6_analysis_report.md) retains the historical per-fact table and explanations.

| Adjudicated | Full | Partial | Missing | Contradicted | Beginning / middle / final |
|---|---:|---:|---:|---:|---|
| A | 1 | 0 | 29 | 0 | 10% / 0% / 0% |
| B | 0 | 12 | 16 | 2 | 40% / 40% / 40% |
| C | 0 | 14 | 12 | 4 | 40% / 50% / 50% |

Relative to the truncated prefix, both pipelines mitigated middle-region loss. B recovered parts of four selected middle facts and C five. Neither fully captured any selected fact. These coverage percentages cannot establish factual accuracy.

The separate cyclic Latin square reorders five intermediate summaries. All 15 case-insensitive regex probes matched only their designated source among the five inputs. Rechecking the stored outputs gave 14, 6, 4, 2 and 2 matches out of 15 per slot at each budget. The 1,024-token sensitivity run completed all five responses. The first extended the 768-token cutoff to 790 without an additional hit. The other four were identical. Lexical hits cannot establish semantic correctness, causal attention patterns or narrative salience.

## 4. Document and verification record

- The PDF has four 595 × 842 pt pages including references. Poppler rendering at 132 dpi and visual inspection covered the title and author, setup, pipeline diagram, both results tables, positional chart, references and footers. No clipping, overlapping text or table overflow was visible. Body text is 10 pt, the abstract 10.5 pt, references 9.6 pt, table text 8.6–9 pt and running labels 8–8.5 pt.
- Checked bibliographic records for [Liu et al.](https://aclanthology.org/2024.tacl-1.9/), [Gutenberg 28054](https://www.gutenberg.org/ebooks/28054), the [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [Ollama](https://ollama.com/), [SparkNotes Book I](https://www.sparknotes.com/lit/brothersk/section1/), [SparkNotes full novel](https://www.sparknotes.com/lit/brothersk/summary/) and [Lin](https://aclanthology.org/W04-1013/). The local raw book credits Constance Garnett. The two SparkNotes page titles and URLs were confirmed through indexed results. Individual human authorship was not independently established.
- Verified the README shell blocks with Bash syntax checks, parsed embedded Python, compared project CLI flags to the argument declarations and checked extraction offsets against the historical bytes. No generation commands were executed. Reproduction uses a fresh copy, separate suite state, isolated frozen outputs and a private positional checkpoint.
- Ran `.venv/bin/python -B -m pytest -p no:cacheprovider -q` offline. All **90 tests passed**. SHA-256 checks matched the pre-revision snapshot of 98 files across data, experiments, other report artifacts, pipeline code and tests, excluding caches and the two revised analytical Markdown files.

## 5. Submission status at the close of Phase 7.1

The [assignment](https://uorhan.github.io/files/NLP-Project-3/) requires local open-source inference and a human-written reference. The saved summarization records support local execution. The unresolved adjudication provenance and unverified reference authorship warrant review. Public texts may overlap model pretraining. At the time of this review the repository excluded the private dataset and positional checkpoint. The subsequent public archive includes the five second-level inputs for the positional study and continues to exclude the private dataset.

Video preparation, the live demonstration, defense answers, accessible code/report sharing and form submission remain pending. The deadline is 20 December 2026 at 23:59. This review ends at Phase 7.1 and does not certify full submission compliance.
