# NLP Project III · Long-document summarization and context window management

Emrehan Metin · [Four-page report](report.pdf) · [Academic results](reports/phase6_academic_results_summary.md) · [Detailed analysis](reports/phase6_analysis_report.md) · [Review and corrections](final_audit.md)

The project summarizes *The Brothers Karamazov* with a local Ollama model. A single-pass baseline uses a sentence-aligned prefix. Two pipelines process the full text in order, summarize individual chunks and repeatedly merge adjacent summaries until the final prompt fits. Chunking follows headings and paragraphs with sentence and token fallbacks.

## Public archive

[PUBLIC_ALLOWLIST.txt](PUBLIC_ALLOWLIST.txt) lists every tracked path. Run `git ls-files | diff -u PUBLIC_ALLOWLIST.txt -` from the repository root to check membership. The submission-specific `.gitignore` excludes other paths by default. Keep private inputs and new runs outside this checkout.

- The [dataset manifests](data/manifests) record hashes, validation, tokenization and model settings. Obtain the source and evaluation texts privately as described below. The tokenizer check reconstructs two calibration prompts from the private Book I file and checks their original SHA-256 hashes.
- The [experiment archive](experiments) pairs each frozen summary hash with the corresponding run’s `baseline_result.json` or `final_result.json`. The [reports](reports) include both ROUGE comparisons, positional results and the [original and adjudicated judgments](reports/human_factual_verification_adjudicated.csv).
- To keep source passages out of the archive, the public JSON exports omit validation context snippets, benchmark excerpts, factual source excerpts and response prose from the benchmark, Map and first Reduce level. Chapter titles identify locations. Measurements, failure records, frozen final summaries and the five second-level positional inputs are preserved. These exports support analysis and the positional study. Never resume a run from them.

## Recorded results

| Novel | Source coverage | Chunks | Calls | Seconds | R-1 F1 | R-2 F1 | R-L F1 | Full / partial / missing / contradicted | First / middle / last |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| A · prefix | 0.48% | 1 | 1 | 114.1 | .382 | .058 | .135 | 1 / 0 / 29 / 0 | 10 / 0 / 0% |
| B · 1,024 balanced | 100% | 566 | 610 | 6,542.2 | .361 | .063 | .143 | 0 / 12 / 16 / 2 | 40 / 40 / 40% |
| C · 2,560 balanced | 100% | 246 | 269 | 3,872.5 | .380 | .067 | .142 | 0 / 14 / 12 / 4 | 40 / 50 / 50% |

A covers 2,335 of 487,754 source tokens. B and C cover every source character. Seconds measure cumulative Ollama request duration including unique recorded failures. Relative to B, C used 55.9% fewer requests and 51.6% fewer generated tokens, with 40.8% lower cumulative request duration. Grouping policy and reduction depth also differed.

The final columns use AI-assisted adjudication. Regional percentages count full plus partial retention among ten selected facts per third. B and C recovered four and five middle facts respectively, all partial. These are coverage measures. They cannot establish general factual accuracy. The 90 original judgments used Turkish renderings. Adjudication on English summaries includes seven individually human-approved corrections and 83 AI-assisted decisions. The adjudicator's identity and environment remain unresolved. See [provenance and limitations](final_audit.md).

## Reproduce in isolation

Use Bash on Linux or WSL2. The examples below are instructions for **future runs**. Sections 4–6 contain local inference commands. The revision itself used only saved outputs. Keep the original directory read-only for reproduction. Never resume a historical experiment. Start a new shell and a new working directory for each independent run or live demonstration.

### 1. Set up a clean working copy

Start in the project root. This copies code and tests, with no archived experiments, suite state or reports. Keep this shell open for the remaining blocks. Use an absolute temporary path on a private filesystem with enough space for the outputs. Python 3.11+ with venv support is required. The recorded interpreter was Python 3.12.3.

```bash
set -euo pipefail
ORIGINAL="$PWD"
RUN="$(mktemp -d /tmp/nlp3.XXXXXXXX)"
export ORIGINAL RUN
cp -R src tests pyproject.toml "$RUN/"
cd "$RUN"
mkdir -p data/{raw,documents,references,manifests} experiments reports
printf 'Private run directory: %s\n' "$RUN"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'rouge-score==0.1.2' 'pytest>=7'
python -m pytest -q
```

The tests use synthetic fixtures and mocks. They require neither data nor a running server. Installation may require a package index. The CLI runs directly from source. To rebuild the paper separately, use a copy containing `docs/build_report.py` and the original `reports/` tables, install `matplotlib==3.11.2` and run `python docs/build_report.py` in that copy. This replaces its `report.pdf`.

### 2. Prepare private data

For a public clone, skip the next block. Use it only if the original directory already contains all five private files.

```bash
cd "${RUN:?}"
for folder in raw documents references; do
  cp -n "$ORIGINAL/data/$folder/"*.txt "data/$folder/"
done
```

Otherwise skip that copy block. Obtain the UTF-8 plain text from [Project Gutenberg eBook 28054](https://www.gutenberg.org/ebooks/28054) and save it unchanged as `data/raw/the_brothers_karamazov_full_book.txt` **inside the new working copy**. The historical file had CRLF line endings and 2,039,141 bytes. The following extraction only accepts that exact file. The offsets preserve the original boundaries, from PART I through THE END including its line ending, and Book I chapters I–V ending before the blank lines introducing Book II.

```bash
cd "${RUN:?}"
python - <<'PY'
from hashlib import sha256
from pathlib import Path
raw = Path("data/raw/the_brothers_karamazov_full_book.txt").read_bytes()
if sha256(raw).hexdigest() != "2e75c187cb750df3f7c910fa90970b264b9a4fee212be2a73c6bb507d9ad22fe":
    raise SystemExit("Different Gutenberg edition or bytes. Do not use these offsets.")
for suffix, start, length in [("clean", 5228, 2014225), ("book1", 5244, 71131)]:
    with Path(f"data/documents/the_brothers_karamazov_{suffix}.txt").open("xb") as dest:
        dest.write(raw[start:start + length])
PY
```

For evaluation, privately obtain the [full plot summary](https://www.sparknotes.com/lit/brothersk/summary/) and [Book I chapter summaries](https://www.sparknotes.com/lit/brothersk/section1/). Save only the summary paragraphs for the novel and the five numbered chapter summary headings and paragraphs for Book I. Exclude the author’s note, analysis, menus and advertisements. Historical copies use UTF-8, CRLF, blank lines between paragraphs and no trailing newline.

| Private path | Whitespace words |
|---|---:|
| `data/references/the_brothers_karamazov_summary.txt` | 1,598 |
| `data/references/the_brothers_karamazov_book1_summary.txt` | 1,103 |

Validate either acquisition path against the archived SHA-256 values. A live edition can change. Record mismatches and treat changed inputs as a different dataset. Keep local text files out of Git. Generation uses only the documents. A client-side guard checks prompt text against reference prefixes to reject leakage. The scorer freezes candidate hashes before loading the reference for scoring.

```bash
cd "${RUN:?}"
python -m src.validate_dataset --output data/manifests/validation.json
python - <<'PY'
import json, os
from pathlib import Path
old = json.loads((Path(os.environ["ORIGINAL"])/"data/manifests/dataset_validation_phase2.json").read_text())
new = json.loads(Path("data/manifests/validation.json").read_text())
for role, entry in old["files"].items():
    if new["files"][role]["sha256"] != entry["sha256"]:
        raise SystemExit(f"Dataset mismatch: {role}")
print("All five files match.")
PY
```

### 3. Check the local model and count tokens without generation

Use the [Ollama runtime](https://ollama.com/) on loopback at `http://localhost:11434`. The recorded CLI and server were 0.40.2. On a new machine provision the exact GGUF tag below with the machine owner's authorization and start the local server. No model installation, model removal or configuration change is part of these commands. If the tag is absent, stop and obtain the matching local artifact before continuing. A tag alone can change over time.

```bash
cd "${RUN:?}"
MODEL='qwen3:4b-instruct-2507-q4_K_M'
ollama --version
ollama list
ollama show "$MODEL"
python -m src.environment --output data/manifests/environment.json
python - <<'PY'
import json
from pathlib import Path
server = json.loads(Path("data/manifests/environment.json").read_text())["ollama"]
if server["server_version"] != "0.40.2":
    raise SystemExit("Different Ollama version. Document this deviation before proceeding.")
model = next(m for m in server["models"] if m["name"] == "qwen3:4b-instruct-2507-q4_K_M")
if model["digest"] != "0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0":
    raise SystemExit("Different model digest")
PY
common=(--model "$MODEL" --num-ctx 4096 --temperature 0.1 --seed 42)
pipeline=("${common[@]}" --overlap 0 --map-max-tokens 256 \
  --intermediate-reduce-max-tokens 512 --final-reduce-max-tokens 1536)
for dataset in book1 full_book; do
  for size in 1024 2560; do
    python -m src.map_reduce --dataset "$dataset" "${pipeline[@]}" \
      --chunk-budget "$size" --reduce-grouping balanced --dry-run \
      --dry-run-output "data/manifests/${dataset}_${size}.json"
  done
done
python - <<'PY'
import json
from pathlib import Path
for file in sorted(Path("data/manifests").glob("*_[12]*.json")):
    run = json.loads(file.read_text())
    stats = run["chunking_statistics"]
    print(file.name, stats["source_token_count"], run["config"]["num_ctx"], stats["chunk_count"])
PY
```

Dry runs read local tokenizer metadata and validate the fully formatted Map requests. Token counts use Python UTF-8 text reads with universal newlines. File hashes use raw bytes. Expect 16,666 tokens for Book I and 487,754 for the novel, versus a configured 4,096 and a model maximum of 262,144. The environment snapshot records Ubuntu 24.04.1 under WSL2, Ryzen 5 5600H, 11.68 GiB VM memory and an RTX 3050 Ti Laptop GPU with 4 GiB VRAM.

### 4. Book I generation and live demonstration

**Runs local inference.** These are the pilot settings. The CLI defaults to greedy packing and no retries. Balanced grouping distributes original source-token weight across contiguous groups. B1 was greedy, B2 balanced. The eight C Map outputs fit directly into Final Reduce, so intermediate grouping was unused. Keep the optional B1 comparison separate from B2. For a two-size demonstration, use B2 and C on the same Book I file.

```bash
cd "${RUN:?}"
PILOT="$(mktemp -d "$RUN/experiments/pilot.XXXXXXXX")"
python -m src.baseline --dataset book1 "${common[@]}" --final-max-tokens 1536 --output-dir "$PILOT/A"
python -m src.map_reduce --dataset book1 "${pipeline[@]}" --chunk-budget 1024 \
  --reduce-grouping balanced --output-dir "$PILOT/B2"
python -m src.map_reduce --dataset book1 "${pipeline[@]}" --chunk-budget 2560 \
  --reduce-grouping balanced --output-dir "$PILOT/C"
# Optional historical greedy comparison
python -m src.map_reduce --dataset book1 "${pipeline[@]}" --chunk-budget 1024 \
  --reduce-grouping greedy --output-dir "$PILOT/B1"
```

**Offline inspection and scoring.** Show Map outputs and the final summaries on screen. For the two-size demo, the B1 directory can be absent. The scoring command writes new files and includes B1 when available.

```bash
cd "${RUN:?}"
python - "$PILOT" <<'PY'
import json, sys
from pathlib import Path
for method in ("B2", "C"):
    folder, = (Path(sys.argv[1])/method).glob("exp_*")
    chunks = json.loads((folder/"map_results.json").read_text())["completed"]
    for item in chunks:
        print(item["chunk_id"], item["response"]["content"])
    print(method, json.loads((folder/"final_result.json").read_text())["final_summary"]["text"])
PY
SCORES="$(mktemp -d "$RUN/reports/pilot.XXXXXXXX")"
methods=()
for name in A B1 B2 C; do
  if [[ "$name" == B1 && ! -d "$PILOT/B1" ]]; then continue; fi
  dirs=("$PILOT/$name"/exp_*)
  [[ ${#dirs[@]} == 1 && -d "${dirs[0]}" ]] || exit 1
  methods+=(--method "$name=${dirs[0]}")
done
python -m src.metrics --dataset book1 "${methods[@]}" --frozen-output "$SCORES/frozen.json" \
  --json-output "$SCORES/scores.json" --csv-output "$SCORES/scores.csv"
cat "$SCORES/scores.csv"
```

ROUGE uses `rouge-score==0.1.2`, Porter stemming, standard ROUGE-L and a single reference per input. Pilot F1 in R-1 / R-2 / R-L order was .466 / .088 / .159 (A), .422 / .082 / .154 (B1), .432 / .068 / .160 (B2) and .456 / .090 / .167 (C).

### 5. Full-book generation and scoring

**Runs local inference.** The suite runs A, C and B, freezes their hashes and computes ROUGE. Its CLI does not expose every report path. Use the new directory below so that each relative output path stays isolated. Changing only `--output-dir` could otherwise replace historical comparisons. The symlinks point only into the private copy.

```bash
cd "${RUN:?}"
FULL="$(mktemp -d "$RUN/full.XXXXXXXX")"
ln -s "$RUN/src" "$FULL/src"
ln -s "$RUN/data" "$FULL/data"
(
  cd "$FULL"
  mkdir experiments reports
  python -m src.run_full_book_suite --base-dir . --output-dir experiments \
    --state-file experiments/suite.json --model "$MODEL" --endpoint http://localhost:11434
  cat reports/phase5_full_book_comparison.csv
)
```

The suite sets balanced grouping, zero overlap, `num_ctx=4096`, temperature 0.1, seed 42, `think=False` and non-streaming requests. The baseline reserves 1,536 output tokens. For standalone full-book Map-Reduce the suite settings correspond to `--reduce-grouping balanced --map-retry-max-tokens 384 --intermediate-reduce-retry-max-tokens 768 --final-reduce-retry-max-tokens 2048` in addition to the pipeline options above and the chosen chunk budget.

One retry per stage request is allowed after a length stop. Map requires the complete 384-token allowance to fit. Reduce uses the smaller of its retry ceiling and remaining context, only if larger than the initial allowance. Neither historical final call retried. See [execution history](reports/phase6_analysis_report.md) for the failed 562-token retry, checkpoint reuse and abandoned run.

**Reproduction limit.** The current suite reserves 768 tokens during intermediate grouping from the start. Historically C finished before D-019 and B reused its first level when the policy changed at level two. Its second level changed from four groups to five. Current code also includes logging fixes. A fresh run may therefore produce a different tree, text, timing and score. Do not treat a fresh run as a replay of those checkpoints or bypass fingerprint checks. The comparison CSV totals cover accepted calls. The paper also counts unique recorded failures.

### 6. Positional study

Reusing the original five B second-level summaries requires the archived checkpoint. The CLI fixes its source directory relative to the working directory. The following copies only the required historical checkpoint into a fresh private directory. The public archive includes the required second-level inputs. A newly generated tree may have a different number of inputs or fail the probe exclusivity check.

```bash
cd "${RUN:?}"
POS="$(mktemp -d "$RUN/position.XXXXXXXX")"
SOURCE=experiments/exp_full_book_c1024_o0_20261212T164157Z_2c19c3ed
mkdir -p "$POS/$SOURCE" "$POS/reports"
ln -s "$RUN/src" "$POS/src"
cp "$ORIGINAL/$SOURCE/reduce_results.json" "$POS/$SOURCE/"
(cd "$POS" && python -m src.positional_experiment --verify-only)
```

**Runs local inference.** The original limit was 768. The complete sensitivity run used 1,024. Each output has its own path. The last command analyzes the imbalanced subset offline.

```bash
(
  cd "${POS:?}"
  for limit in 768 1024; do
    python -m src.positional_experiment --num-predict "$limit" \
      --raw-output "experiments/raw_$limit.json" --report-json "reports/slots_$limit.json" \
      --report-csv "reports/slots_$limit.csv"
  done
  python -m src.positional_experiment --sensitivity-from experiments/raw_768.json --num-predict 1024
)
```

The five rotations use 15 source-specific lexical probes. Case-insensitive regex matches cannot establish semantic correctness. For reporting use the raw-count difference `100 × (16/30 − 12/45) = 26.67` percentage points. Historical JSON subtracts rounded percentages. See [protocol](EXPERIMENT_PROTOCOL.md) and [decisions](DECISION_LOG.md).

## Scope and submission

Both public texts may have appeared in pretraining. Individual reference authorship and the AI adjudication environment remain unverified. The blinded model-quality review is incomplete. No statistical or causal generalization follows from this one novel. This repository provides the code and report. The [course submission](https://uorhan.github.io/files/NLP-Project-3/) also requires the English video, live tests, defense answers and submission through the course form.
