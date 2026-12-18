"""Build the four-page English report from checked-in tables without model access.

Run from any directory with Python 3.12 and Matplotlib 3.11.2. The narrative
describes fixed historical runs. Check the prose if changing any source table.
"""

import csv
from collections import Counter
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.textpath import TextToPath

ROOT = Path(__file__).resolve().parents[1]
W, H, M = 595, 842, 43
WIDTH = W - 2 * M
INK, NAVY, TEAL = "#202e3b", "#133550", "#006e69"
SLATE, LINE, PALE = "#455e70", "#bfcfd6", "#e7f4f1"
SANS, SERIF = "DejaVu Sans", "STIXGeneral"
BODY = 10
mpl.rcParams.update({"pdf.fonttype": 42, "text.parse_math": False})
measure = TextToPath()


def rows(name):
    with (ROOT / "reports" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def width(text, size, family, weight):
    prop = FontProperties(family=family, size=size, weight=weight)
    return measure.get_text_width_height_descent(text, prop, False)[0]


class Page:
    """Lay out text from top to bottom in PDF points, with fixed margins."""

    def __init__(self, number, section):
        self.fig = Figure(figsize=(W / 72, H / 72))
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
        self.ax.set_axis_off()
        self.number = number
        self.text(M, 24, "NLP PROJECT III    /    LONG-DOCUMENT SUMMARIZATION", 8, TEAL, bold=True)
        self.text(W-M, 24, section.upper(), 8, SLATE, align="right")
        self.line(39)
        self.line(799)
        self.text(M, 809, "Emrehan Metin", 8.5, SLATE)
        self.text(W-M, 809, f"{number}   /   4", 8.5, NAVY, bold=True, align="right")
        self.y = 55

    def line(self, y, color=LINE):
        self.ax.plot([M, W-M], [y, y], color=color, lw=0.65)

    def box(self, x, y, w, h, color):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))

    def text(self, x, y, text, size, color=INK, *, bold=False, family=SANS,
             align="left", available=WIDTH):
        weight = "bold" if bold else "normal"
        if width(text, size, family, weight) > available + 0.2:
            raise ValueError(f"Text exceeds {available} pt on page {self.number}: {text}")
        self.ax.text(x, y, text, va="top", ha=align, fontsize=size,
                     fontfamily=family, weight=weight, color=color)

    def paragraph(self, text, size=BODY, *, leading=None, after=8, indent=0, color=INK):
        line = ""
        for word in text.split():
            trial = f"{line} {word}".strip()
            if line and width(trial, size, SERIF, "normal") > WIDTH-indent-2:
                self.text(M+indent, self.y, line, size, color, family=SERIF)
                self.y += leading or size * 1.36
                line = word
            else:
                line = trial
        self.text(M+indent, self.y, line, size, color, family=SERIF)
        self.y += (leading or size * 1.36) + after

    def heading(self, title, *, large=False):
        self.y += 5
        self.text(M, self.y, title, 16 if large else 12.2, NAVY, bold=True)
        self.y += 27 if large else 20

    def caption(self, text):
        self.text(M, self.y, text, 9, TEAL, bold=True)
        self.y += 16

    def table(self, headings, data, sizes, *, highlights=(), left=(0,), height=18, size=8.6):
        assert sum(sizes) == WIDTH
        for i, row in enumerate([headings, *data]):
            bg = NAVY if i == 0 else PALE if i in highlights else "#f2f6f8" if i % 2 else "white"
            self.box(M, self.y, WIDTH, height, bg)
            x = M
            for j, (value, w) in enumerate(zip(row, sizes, strict=True)):
                self.text(x+6 if j in left else x+w/2, self.y+(height-size)/2-0.6,
                          str(value), size, "white" if not i else INK, bold=i == 0,
                          align="left" if j in left else "center", available=w-6)
                x += w
            self.y += height
        self.line(self.y)
        self.y += 10

    def save(self, pdf):
        print(f"Page {self.number} ends at {self.y:.1f} pt, footer begins at 799 pt")
        if self.y > 797:
            raise ValueError("Shorten the page before exporting.")
        pdf.savefig(self.fig)


def introduction(pdf):
    p = Page(1, "Study design")
    p.text(M, 60, "Summarizing The Brothers Karamazov", 24, NAVY, family=SERIF, bold=True)
    p.text(M, 89, "within a 4,096-token context window", 24, NAVY, family=SERIF, bold=True)
    p.text(M, 128, "Emrehan Metin", 11, TEAL, bold=True)
    p.y = 161
    p.caption("ABSTRACT")
    p.paragraph(
        "How much of a novel survives hierarchical Map-Reduce summarization? A local Qwen3 model "
        "processed a 487,754-token novel in chunks of up to 1,024 or 2,560 tokens. A single-pass "
        "baseline saw only the opening 0.48% yet achieved the highest ROUGE-1 F1 (0.382). Under AI-assisted adjudication, "
        "it retained one of 30 selected plot facts. The two pipelines partially retained 12 and 14, "
        "respectively, including four and five from the middle third. Neither fully retained a selected fact. "
        "In a separate test of intermediate reduction, lexical matches were most frequent for the first "
        "input. Processing the entire text improved coverage of the middle while leaving substantial "
        "information loss during synthesis.", size=10.5, after=13)
    p.line(p.y)
    p.y += 9
    p.heading("1   Research question")
    p.paragraph(
        "A long context can still leave information hard to retrieve. In “Lost in the Middle,” Liu et al. [1] observed poorer "
        "retrieval from the middle of prompts in question answering and key–value tasks. In narrative "
        "summarization, a detail may also disappear when several summaries are compressed into one. "
        "Where a fact occurs in the novel and where its summary appears in a prompt are distinct positions.")
    p.paragraph(
        "This study asks whether processing the complete novel recovers middle-region events missing "
        "from a truncated summary, how well lexical overlap reflects that recovery, and how the order "
        "of intermediate summaries relates to what survives the next reduction.")
    p.heading("2   Text and local inference")
    p.paragraph(
        "The source was Constance Garnett’s English translation of The Brothers Karamazov [2], "
        "from Part I through The End. Book I, chapters I–V, served as a pilot. The local GGUF "
        "tokenizer counted 16,666 tokens in the pilot and 487,754 in the novel. The latter is 119.08 times "
        "the configured window and 1.86 times the model’s native context limit [3].")
    p.paragraph(
        "In a preliminary benchmark on three Book I excerpts, each repeated twice, Qwen3 4B generated "
        "18.06 tokens per second on average and finished all six responses within 384 tokens. Qwen3 8B "
        "and Granite 4.2 8B averaged 5.93 and 5.19 tokens per second. Throughput and completion guided "
        "model selection. The planned blinded quality review remains incomplete.", after=12)
    p.caption("Table 1.   Configuration for the summarization runs")
    p.table(["Component", "Recorded setting"], [
        ("Local model", "qwen3:4b-instruct-2507-q4_K_M   ·   GGUF Q4_K_M"),
        ("Software", "Ollama 0.40.2 [4], Python 3.12.3, Ubuntu 24.04.1 under WSL2"),
        ("Hardware", "Ryzen 5 5600H, RTX 3050 Ti Laptop (4 GiB), 11.68 GiB VM RAM"),
        ("Context", "num_ctx = 4,096 tokens     ·     model maximum = 262,144 tokens"),
        ("Generation", "temperature = 0.1, seed = 42, think = false, stream = false"),
        ("Evaluation", "rouge-score 0.1.2, Porter stemming, standard ROUGE-L"),
    ], [109, 400], left=(0, 1), height=20, size=9)
    p.paragraph(
        "The Python tokenizer uses the model’s vocabulary and merge rules. Its formatted prompt counts "
        "matched Ollama in 27 checks across the three candidates. Word counts use whitespace boundaries.",
        size=9.6, color=SLATE)
    p.save(pdf)


def pipeline(p):
    p.caption("Figure 1.   Ordered summarization of the full novel")
    xs = [M, M+135, M+270, M+405]
    for i, (x, title, detail) in enumerate(zip(xs, ["Split", "Map", "Reduce", "Final"],
                                               ["Book order", "One per chunk", "Group and repeat", "One summary"])):
        p.box(x, p.y, 104, 42, PALE if i in (1, 2) else "#eaf0f5")
        p.text(x+52, p.y+6, title, 10, NAVY, bold=True, align="center")
        p.text(x+52, p.y+22, detail, 8.4, SLATE, align="center")
        if i:
            p.ax.annotate("", (x-4, p.y+21), (x-27, p.y+21),
                          arrowprops=dict(arrowstyle="->", lw=1.3, color=TEAL))
    p.y += 52
    p.paragraph(
        "B used 566 chunks, then 33, 5 and 1 intermediate summaries. C used 246 chunks, then 16 and 3. "
        "Each pipeline made one further call for its final summary.", size=9.6, color=SLATE)


def methods(pdf):
    p = Page(2, "Methods and results")
    p.heading("3   From chapters to a single summary", large=True)
    p.paragraph(
        "The baseline (A) summarized a sentence-aligned prefix with its own single-pass prompt. "
        "It used 2,335 source tokens and explicitly omitted 485,419. Methods B and C used the same "
        "Map-Reduce templates with chunk limits of 1,024 and 2,560 tokens. The splitter tracked "
        "book and chapter headings, packed paragraphs and split oversized passages by sentence or token limit. "
        "Non-overlapping chunks covered every source character in order. The Book I prefix covered 13.99% of the pilot.")
    pipeline(p)
    p.paragraph(
        "Map summarized each excerpt independently, with instructions to preserve chronology, relationships and uncertainty. Reduce combined adjacent summaries, balancing "
        "groups by the number of original source tokens represented. The pipeline repeated this step "
        "until the formatted final prompt and its output allowance fit together. The pilot compared "
        "greedy packing with balanced grouping at 1,024 tokens.")
    p.paragraph(
        "The initial output limits were 256 tokens for Map, 512 for intermediate Reduce and 1,536 for "
        "the final summary or baseline. The full-book pipelines allowed one retry after a length stop. "
        "Map retries required space for 384 tokens. Reduce retries used at most 768 intermediate or 2,048 final "
        "tokens, capped by remaining context. B completed two intermediate retries at the higher limit. C completed one Map and one intermediate retry. Neither final call needed a retry.")
    p.heading("4   Cost and reference overlap")
    p.paragraph(
        "Each output was frozen before scoring against the corresponding SparkNotes summary "
        "(1,103 pilot words [5], 1,598 full-book words [6]). ROUGE [7] measures overlap in unigrams, "
        "bigrams and longest common subsequences. References were excluded from prompts.", after=10)
    p.caption("Table 2.   Recorded requests, cumulative duration and ROUGE F1 by input")
    labels = ["A   Prefix", "B   1,024 greedy", "B   1,024 balanced", "C   2,560", "A   Prefix",
              "B   1,024 balanced", "C   2,560 balanced"]
    data = []
    for row, label in zip(rows("phase6_comparative_summary.csv"), labels, strict=True):
        data.append(["Book I" if row["dataset"] == "book1_pilot" else "Novel", label,
                     row["chunk_count"], row["true_all_attempts_llm_requests"],
                     f"{float(row['true_total_duration_s']):,.1f}", row["final_summary_words"],
                     *(f"{float(row[k+'_f1']):.3f}" for k in ["rouge1", "rouge2", "rougeL"])])
    p.table(["Input", "Method", "Chunks", "Calls", "Seconds", "Words", "R-1", "R-2", "R-L"],
            data, [51, 112, 50, 41, 61, 51, 47, 47, 49], left=(0, 1), highlights=(5, 6, 7), height=20, size=9)
    p.paragraph(
        "Calls and cumulative Ollama request duration include recorded failures (four for B, three for C). "
        "The separate abandoned run of 116 calls contributed no outputs. Pauses and one interruption "
        "without a recorded duration are excluded.", size=9.6, color=SLATE)
    p.paragraph(
        "For Book I, balancing the 1,024-token run raised ROUGE-1 F1 from 0.422 to 0.432 and lowered "
        "ROUGE-2 F1 from 0.082 to 0.068. The 2,560-token run required no intermediate reduction. "
        "Its 766 words correspond to a candidate-to-reference length ratio of 0.694.")
    p.paragraph(
        "For the novel, C used 55.9% fewer requests and 51.6% fewer generated tokens (55,377 vs. "
        "114,435) than B. Cumulative request duration was 40.8% lower. C led on ROUGE-2, while B "
        "led on ROUGE-L by 0.001. The prefix led on ROUGE-1 despite seeing less than 1% of the text.")
    p.save(pdf)


def facts_table(p):
    records = rows("human_factual_verification_adjudicated.csv")
    data = []
    for label, suffix in [("Provisional AI", "ai_label_original"), ("Original human", "human_label_raw"),
                          ("Adjudicated", "adjudicated_label")]:
        for method in "ABC":
            key = f"method_{method}_{suffix}"
            counts = Counter(r[key] for r in records)
            kept = [sum(r[key] in ("Fully retained", "Partially retained")
                        for r in records if r["region"] == region)
                    for region in ("beginning", "middle", "final")]
            data.append([label, method, *(counts[k] for k in
                         ["Fully retained", "Partially retained", "Missing", "Contradicted"]),
                         " / ".join(str(n * 10) for n in kept), f"{sum(kept)}/30"])
    p.caption("Table 3.   Plot facts by evaluation layer and method")
    p.table(["Evaluation", "Run", "Full", "Partial", "Missing", "Conflict", "First / Mid / Last (%)", "Kept"],
            data, [110, 36, 37, 44, 52, 53, 125, 52], highlights=(7, 8, 9), height=17, size=8.6)


def position_plot(p):
    records = rows("phase6_positional_experiment_p1024.csv")
    totals = [sum(int(r["probes_retained"]) for r in records if int(r["slot"]) == i)
              for i in range(1, 6)]
    p.caption("Figure 2.   Lexical matches by prompt position, 1,024-token output limit")
    y = p.y
    for i, hits in enumerate(totals):
        top = y + 16*i
        p.text(M+2, top+1, f"Slot {i+1}", 8.5, SLATE)
        p.box(M+50, top+1, 355, 9, "#e9eff2")
        p.box(M+50, top+1, 355*hits/15, 9, TEAL)
        p.text(W-M-1, top+1, f"{hits}/15    {hits/15:.2%}", 8.5, NAVY, align="right")
    p.y += 87


def retention(pdf):
    p = Page(3, "Retention and position")
    p.heading("5   Which events survived?", large=True)
    p.paragraph(
        "Thirty compound plot facts were selected from the novel before inspecting the final B and C "
        "summaries, ten per token third. Full retention requires every registered detail. Partial retention "
        "requires a substantive subset. Missing means no substantive detail survived. A direct contradiction "
        "takes precedence. Each regional percentage counts full plus partial retention out of ten.")
    facts_table(p)
    p.paragraph(
        "The 90 original human judgments used selected Turkish renderings. Adjudication of the original English "
        "summaries produced seven individually human-approved corrections and 83 AI-assisted rubric "
        "decisions. The AI system and its execution environment are undocumented. No independent human "
        "review verified all 83 decisions.")
    p.paragraph(
        "After adjudication, both pipelines recovered middle-region information absent from A. B partially retained four "
        "middle facts and C five. Across the novel, all 12 facts counted for B and all 14 for C were partial. "
        "The resulting 40.0% and 46.7% measure selected fact coverage. They cannot quantify overall factual "
        "accuracy. Neither reviewed profile shows a trough in the middle.")
    p.heading("6   Position within an intermediate prompt")
    p.paragraph(
        "A cyclic Latin square placed each of B’s five second-level summaries in each slot once over five rotations. "
        "Each prompt contained 2,697 tokens. Three source-specific lexical probes per summary used case-insensitive regular expressions. Each "
        "matched only its source among the inputs. A match to any alternative in an expression counted "
        "once per output. For example, “funeral” alone can register a hit even if the account is wrong.")
    position_plot(p)
    p.paragraph(
        "All five responses in the 1,024-token sensitivity run stopped without truncation. The first and last slots together "
        "yielded 16/30 matches versus 12/45 in the middle three, a difference of 26.67 percentage points. "
        "The first slot accounts for the advantage. Matches did not rebound in the final slot.")
    p.paragraph(
        "At the original 768-token limit, one response was cut off. With 1,024 available, it continued "
        "to 790 tokens without adding a probe match. The other four responses were identical. Both "
        "budgets therefore yielded the same lexical counts. These probes cannot establish semantic correctness.")
    p.paragraph(
        "Document thirds and prompt slots describe different locations. B’s third reduction omitted the Grand "
        "Inquisitor episode despite its presence at level two. The episode occurs in the first third "
        "of the novel, but its summary occupied the second input slot during that reduction.")
    p.save(pdf)


def discussion(pdf):
    p = Page(4, "Interpretation")
    p.heading("7   Discussion and limitations", large=True)
    p.paragraph(
        "The baseline’s ROUGE-1 F1 of 0.382 narrowly exceeded C’s 0.380. Its summary was longer "
        "(912 vs. 782 words) and had higher unigram recall (0.303 vs. 0.286), while C achieved higher "
        "precision (0.568 vs. 0.516). The baseline retained none of the 28 selected facts after Book I. "
        "With only one run per condition, the small overlap differences support no significance claim.")
    p.heading("Why the two trees differed")
    p.paragraph(
        "After an intermediate retry exhausted its remaining context, grouping for B’s second level "
        "reserved 768 output tokens. This reduced the input limit to 3,328 and changed four groups to "
        "five. A direct final prompt over the five summaries would require 2,731 tokens. "
        "With 1,536 reserved for output, the total was 4,267, exceeding the window by 171 tokens.")
    p.paragraph(
        "An extra intermediate step used a different prompt of 2,717 tokens and produced 548 tokens "
        "(348 words). C’s three second-level summaries fit directly in a 1,613-token final prompt. "
        "Chunk size, grouping policy and tree depth varied together, so the cost and retention differences "
        "cannot be attributed to chunk size alone.")
    p.heading("Where meaning changed")
    p.paragraph(
        "B’s final synthesis described Ilusha’s schoolmates as siblings. C’s first reduction changed "
        "Dmitri’s written threat into a confession to a completed murder. C retained parts of two more "
        "selected facts than B but also contradicted four facts compared with B’s two. These errors "
        "illustrate why the distinction between partial retention and contradiction matters.")
    p.heading("Limits of the evidence")
    p.paragraph(
        "The review changed 48 of 90 original human labels. Comparing the layers cannot separate "
        "translation effects from differences in rubric application. B’s preliminary U-shaped profile "
        "disappeared after adjudication. Each regional estimate rests on just ten compound facts. "
        "SparkNotes supplied published references, but the individual authorship of the summaries "
        "has not been independently verified.")
    p.paragraph(
        "This study covers one novel, one quantized model and a fixed seed. The novel and reference "
        "summaries may have appeared in pretraining. Reference length and spelling differences can "
        "affect overlap. The five rotations reuse the same material and do not identify an attention "
        "mechanism or isolate narrative salience.")
    p.heading("8   Conclusion")
    p.paragraph(
        "Hierarchical summarization mitigated middle-document loss relative to prefix truncation in "
        "this case. The intermediate test still favored earlier inputs. A useful next comparison would "
        "hold grouping policy constant and include independent human assessment of the English outputs.")
    p.heading("References")
    entries = [
        ("N. F. Liu et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. "
         "Transactions of the Association for Computational Linguistics, 12, 157–173. doi:10.1162/tacl_a_00638"),
        "F. Dostoyevsky. The Brothers Karamazov. Trans. C. Garnett. Project Gutenberg, eBook 28054. https://www.gutenberg.org/ebooks/28054",
        "Qwen Team. Qwen3-4B-Instruct-2507. Model card. https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
        "Ollama. Local model runtime. https://ollama.com/",
        "SparkNotes. The Brothers Karamazov. Author’s Note & Book 1, Chapters 1–5. Chapter summaries only. https://www.sparknotes.com/lit/brothersk/section1/",
        "SparkNotes. The Brothers Karamazov. Full Book Summary. https://www.sparknotes.com/lit/brothersk/summary/",
        "C.-Y. Lin (2004). ROUGE: A Package for Automatic Evaluation of Summaries. Text Summarization Branches Out, 74–81. Association for Computational Linguistics. https://aclanthology.org/W04-1013/",
    ]
    for i, entry in enumerate(entries, 1):
        p.text(M, p.y, f"[{i}]", 8.4, TEAL, bold=True)
        p.paragraph(entry, size=9.6, leading=12, after=6, indent=19)
    p.save(pdf)


if __name__ == "__main__":
    from io import BytesIO

    output = BytesIO()
    with PdfPages(output, metadata={"Author": "Emrehan Metin", "CreationDate": None,
                                   "Title": "Summarizing The Brothers Karamazov within a 4,096-token context window"}) as pdf:
        for page in (introduction, methods, retention, discussion):
            page(pdf)
    (ROOT / "report.pdf").write_bytes(output.getvalue())
