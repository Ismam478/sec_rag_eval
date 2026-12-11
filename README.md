# RAG Q&A over PDFs: parent-child retrieval with table summaries

A local question-answering pipeline for PDF documents. It parses a PDF (keeping tables as tables), splits it into sections, indexes small search units that point back to larger passages, retrieves the best passages for a question, and has an OpenAI model answer **only from those passages**, with page citations. A separate script scores the pipeline with [Ragas](https://docs.ragas.io/).

## How it works

```mermaid
flowchart LR
    P[PDF] --> L["Load<br/>unstructured hi_res"]
    L --> C["Chunk by title<br/>max 1500 chars"]
    C --> T{Element type}
    T -->|text| S["Children: sentences<br/>Parent: full chunk"]
    T -->|table| M["Child: LLM summary<br/>Parent: raw HTML table"]
    S --> E[Embed children]
    M --> E
    E --> DB[("Chroma: children<br/>parent_store.json: parents")]
    Q[Question] --> R["Embed, top 9 children,<br/>map to parents, keep 3"]
    DB --> R
    R --> A["LLM answers from<br/>the parents only"]
    A --> O["Answer + sources"]
```

1. **Load** (`src/document_loader.py`): `partition_pdf` with the `hi_res` strategy and table-structure inference, so tables come out as table elements with HTML. Elements classified as `UncategorizedText` are dropped.
2. **Chunk** (`src/chunking.py`): `chunk_by_title` groups elements into sections of at most 1,500 characters (short ones under 500 are combined; sections may span pages). Tables are never merged with text; a large table is split into `TableChunk` pieces.
3. **Index** (`src/chunking.py`): this is a parent-child index.
   - **Text:** each chunk is the *parent*. Its sentences are the *children* that get embedded (`text-embedding-3-small`) and stored in Chroma.
   - **Tables:** a grid of numbers embeds poorly, so `gpt-4o-mini` writes a short summary of the table. The summary is the child that gets embedded, and the raw HTML table is the parent.
   - Parents (text, page number, type) are saved in `parent_store.json`, linked to their children by id.
4. **Retrieve** (`src/db_retrieval.py`): embed the question, fetch the 9 nearest children, map them to their parents, remove duplicates, and keep the top 3 parents.
5. **Answer** (`main.py`): the parents are given to the model (`gpt-5-nano`) inside `<excerpts>` tags, each labelled with its page. The system prompt tells it to use only the excerpts, quote numbers exactly, check the row and column of a table before answering, say "I can't find that in the document." when the answer is missing, and end with the pages it used.

### Design choices

- **Small units to find, big units to read.** Sentences match a question precisely, but they are too short to answer from. Returning the whole parent gives the model the surrounding context.
- **The model reads the raw table, never the summary.** The summary exists only to be found. Answering from it would risk wrong or rounded numbers, so retrieval always returns the original table.
- **The model is told to answer only from the excerpts,** and the excerpts are marked as document text, not instructions.

## Setup

**Prerequisites**

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- System packages for local PDF parsing: [poppler](https://poppler.freedesktop.org/) and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (see [Unstructured's installation guide](https://docs.unstructured.io/open-source/installation/full-installation)). The first `hi_res` run may also download layout-detection models.
- An OpenAI API key

```bash
git clone https://github.com/Ismam478/rag_qa_project.git
cd rag_qa_project
uv sync
```

Create a `.env` file in the project root (it is git-ignored; never commit it):

```
OPENAI_API_KEY=your-key-here
```

Put the PDF you want to query at `data/roadmap.pdf`. The `data/` folder is git-ignored, so no document is included in the repo; to use a different file, change `FILE_PATH` in `main.py`.

## Usage

Run everything from the project root, because the database paths are relative.

```bash
uv run python main.py
```

On the first run there is no index, so the program parses the PDF, summarises the tables, embeds the children and builds the index. This is slow and makes paid API calls. After that, it reuses the index and goes straight to the question prompt. Type `exit` to quit.

To index a different document, delete `chroma_db/` and `parent_store.json`, change `FILE_PATH`, and run again.

To score the pipeline:

```bash
uv run python evaluate_pipeline.py
```

This runs a golden set of questions with reference answers through retrieval and generation, then grades them with Ragas (context precision, context recall, faithfulness, answer relevancy) and writes `rag_evaluation_report.csv`. The golden set must match the document you ingested; no scores are published here yet.
# sec-rag-eval

A Retrieval-Augmented Generation (RAG) question-answering pipeline over a long financial filing (Apple's FY2025 Form 10-K), with a measured evaluation. The focus of the project is **tables**: a 10-K has dozens of them, and plain text chunking handles them badly. This repo indexes a *summary* of each table for search, but gives the model the *raw table* to answer from.

It comes with a 41-question evaluation set and a [Ragas](https://docs.ragas.io) scoring script, and the experiment history is documented below, including the changes that did not work.

## Results

Evaluated on 41 questions about Apple's FY2025 10-K (12 single-passage, 16 numeric/table, 9 multi-hop, 4 unanswerable). Latest run:

| Metric | Score |
|---|---|
| Context precision | 0.73 |
| Context recall | 0.79 |
| Faithfulness | 0.80 |
| Answer relevancy | 0.57 |

Notes on reading these numbers:

- **Scores vary between runs.** Across three runs with similar retrieval, faithfulness was 0.86, 0.75 and 0.80. The answering model (`gpt-5-nano`) cannot be run at a fixed temperature, and the judge model also varies. Treat differences of about 0.1 on a single run as noise.
- **Answer relevancy is pulled down by correct refusals.** Ragas scores an "I don't know" answer as 0. All four unanswerable questions score 0.00 on this metric even though the model correctly refuses them, and answers that admit missing information also score 0.
- **A simple retrieval check, next to Ragas.** For each answerable question, I check whether the figures in the reference answer (numbers with three or more digits, years excluded) appear in the retrieved passages. In the latest run, **22 of 27** questions that contain such figures had at least half of them in the retrieved text. This is a rough heuristic, and it can only tell whether the right text reached the model, not whether the final answer was right.

## How it works

```
PDF
 └─ Unstructured (hi_res, table structure inference)  ──►  elements (text, tables)
     └─ chunk_by_title (≤1500 chars)  ──►  parent chunks
         ├─ Text parent   ─► children = its sentences          ─► embedded in Chroma  (child_type="Text")
         └─ Table parent  ─► child = LLM-written description    ─► embedded in Chroma  (child_type="Table")
                              parent = the raw table (HTML), kept in parent_store.json

Question
 └─ embed ─► search Text children and Table children separately (20 each)
     └─ map hits back to their parents, drop duplicates and very short text fragments
         └─ sort by distance, keep the top 5  ──►  LLM answers from the parents only
```

Key design choices:

- **Parent-child retrieval.** Small pieces (sentences, table descriptions) are good for *searching*, big pieces are good for *answering*. The LLM never sees the summaries, only the parent text or the raw table.
- **Summaries for tables.** A raw HTML table embeds poorly. Each table gets a short description (what it is, the years and units, the main row names, and questions it answers) written by `gpt-4o-mini` at temperature 0. The prompt tells it not to copy numbers.
- **Two search lanes.** A table has one summary but a text section has dozens of sentences, so a single search is dominated by text. Text and table children are queried separately (`where` filter on `child_type`) and then merged by distance.
- **Table-aware answer prompt.** The system prompt tells the model to check the row, column and period before taking a number from a table, to show calculations, and to refuse with a fixed sentence if the excerpts do not contain the answer.

Models: `text-embedding-3-small` (embeddings), `gpt-4o-mini` (table summaries and Ragas judge), `gpt-5-nano` (answers).

## Repository layout

| Path | What it does |
|---|---|
| `main.py` | Builds the index if it does not exist, then starts an interactive question loop |
| `evaluate_pipeline.py` | Runs the 41 evaluation questions, answers them, scores them with Ragas, and writes `rag_evaluation_report.csv` |
| `src/document_loader.py` | Parses the PDF with Unstructured and removes headers, footers and uncategorized fragments |
| `src/chunking.py` | Chunks by title, summarizes tables, embeds children and writes the parent store |
| `src/db_retrieval.py` | Two-lane search, parent lookup, filtering and ranking |

`chroma_db/`, `parent_store.json`, `data/` and `rag_evaluation_report.csv` are generated or local and are listed in `.gitignore`.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

1. **System packages.** The `hi_res` PDF strategy needs [Poppler](https://poppler.freedesktop.org/) and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed and available on your `PATH` (see [Unstructured's installation guide](https://docs.unstructured.io/open-source/installation/full-installation)). The first run may also download layout-detection models.
2. **Clone and install dependencies** (versions are pinned in `uv.lock`):
   ```bash
   git clone https://github.com/Ismam478/sec_rag_eval.git
   cd sec_rag_eval
   uv sync
   ```
3. **Add your API key.** Copy `.env.example` to `.env` and set your OpenAI key (`.env` is git-ignored; never commit it):
   ```text
   OPENAI_API_KEY=your_openai_api_key_here
   ```
4. **Add the document.** Download Apple's Form 10-K for the fiscal year ended September 27, 2025 (from Apple's investor relations site or SEC EDGAR) and save it as:
   ```text
   data/apple_10_k_file.pdf
   ```

## Usage

Ask questions interactively (the first run parses the PDF and builds the index, which takes a while because it runs layout models, OCR and one embedding request per sentence):

```bash
uv run python main.py
```

Run the evaluation and write `rag_evaluation_report.csv`:

```bash
uv run python evaluate_pipeline.py
```

Run both commands from the project root, because the database paths are relative.

**Rebuilding the index.** `main.py` skips indexing when both `chroma_db/chroma.sqlite3` and `parent_store.json` exist. After changing the parsing, chunking or summary prompt, **delete the `chroma_db/` folder and `parent_store.json`** and run again. This is required: the indexing code creates the collection with `create_collection`, which raises an error ("Collection [Child_Collection] already exists") if an old index is still there.

## Evaluation set

`evaluate_pipeline.py` contains 41 questions with reference answers:

| Group | Questions | What it tests |
|---|---|---|
| Single-passage | 12 | Finding facts stated once in the text (employees, risk owners, legal rulings, holders of record) |
| Numeric / table | 16 | Reading a figure from the right row, column and year |
| Multi-hop | 9 | Combining passages or calculating (tax rate change, free cash flow, margins) |
| Unanswerable | 4 | The filing does not contain the answer (iPhone units, CEO pay, guidance, AI-specific spending); the correct output is a refusal |

The reference figures were cross-checked against the text of the filing. Calculated answers (for example free cash flow = operating cash flow minus capital expenditure) show their inputs.

`evaluate_pipeline.py` keeps its own copy of the answer prompt. It is close to the one in `main.py`, but not identical: when the excerpts lack the answer, the evaluation prompt makes the model reply "I don't know based on the provided document.", while `main.py` uses "I can't find that in the document."


## Experiment log

Each row is one change to the pipeline. "Figures retrieved" is the heuristic described above (22/27 is the final value).

| Step | Precision | Recall | Faithfulness | Figures retrieved |
|---|---|---|---|---|
| Separate text and table searches (7 passages) | 0.64 | 0.75 | 0.77 | 22 / 27 |
| 5 passages (3 text + 2 table) | 0.66 | 0.72 | 0.76 | 22 / 27 |
| Merge both lanes and sort by distance | 0.73 | 0.76 | 0.79 | 22 / 27 |
| Wider candidate pool, keep top 5 by distance | 0.73 | 0.76 | 0.86 | 22 / 27 |
| *Tried and reverted:* extra index entries from table questions, plus skipping small tables | 0.66 | 0.68 | 0.72 | 18 / 27 |
| **Final:** top 5 by distance, short boilerplate text removed | **0.73** | **0.79** | **0.80** | **22 / 27** |

\* Ragas failed on every row at that point (the judge model rejected the temperature that Ragas sets), so only the figure check was available. This was fixed by changing the judge model.

What I learned:

- **Retrieval, not the LLM, caused most "I don't know" answers.** On an early run the model refused 12 answerable questions, because the retrieved passages did not contain the figure. Checking whether the reference figures appear in the retrieved text separates retrieval problems from generation problems.
- **Tables were never retrieved at first** because one summary competes with dozens of sentences. Separate searches per type fixed this.
- **Order matters for precision.** Putting text first and tables last gave low context precision even when the answer was present. Sorting by distance raised precision from 0.66 to 0.73.
- **A "fix" can hurt.** Adding a size filter that skipped small tables also removed real, short tables (tax rate, interest-rate sensitivity), and the extra index entries made large statements match almost every question. Figures retrieved dropped from 22 to 18, so both changes were reverted.

## Known limitations

- **The cash flow statement is sometimes missed.** Questions that need it (capital expenditure, cash paid for taxes) still fail. A few large tables and boilerplate passages ("Net sales" table, auditor consent text) appear for many unrelated questions and take up slots among the 5 passages.
- **Five answerable questions still fail the figure check** (the figures they need never reach the model), which is why the retrieved-figures count stops at 22 of 27.
- **Scores come from one small judge model** (`gpt-4o-mini`) and one run per configuration, so small differences are not significant.
- **One document only.** Parsing and prompts were tuned on this filing; other documents are untested.
- **Cost and speed.** Indexing embeds each sentence in a separate request and summarizes every table with an LLM call, so building the index is slow.

## Possible next steps

- Add keyword search (for example BM25) next to the embedding search, so exact phrases such as "cash paid for income taxes" match directly.
- Embed in batches instead of one request per sentence.
- Run each evaluation several times and report the average and range.
- Hand-score a sample of answers next to the Ragas scores.
## Project structure

```
main.py                  index if needed, then interactive Q&A
evaluate_pipeline.py     Ragas evaluation against a golden set
src/
  document_loader.py     PDF -> cleaned elements (unstructured)
  chunking.py            chunking, table summaries, parent-child indexing
  db_retrieval.py        query -> children -> parent passages
chroma_db/               vector index of children (generated, git-ignored)
parent_store.json        parent passages (generated, git-ignored)
data/                    your PDFs (git-ignored)
```

## Tech stack

Python 3.12, `uv`, [Unstructured](https://github.com/Unstructured-IO/unstructured) (local parsing and chunking), [Chroma](https://www.trychroma.com/), the OpenAI API (`text-embedding-3-small`, `gpt-4o-mini`, `gpt-5-nano`), [Ragas](https://docs.ragas.io/) for evaluation.

## Limitations

- **Parsing can lose or fragment text.** The loader drops elements classified as `UncategorizedText`, and page headers and footers are kept. On one test PDF, some short lines appeared to be missing and some fragments were left orphaned. Always inspect `parent_store.json` after indexing a new document.
- **Table quality depends on the parser.** Large tables are split into pieces, and a summary is written for each piece separately.
- **Retrieval always returns up to 3 passages,** even for unrelated questions, because there is no relevance cutoff. The model is relied on to say the answer is not in the document.
- **One document at a time, and indexing is not incremental.** Any change means rebuilding the index.
- **Indexing is slow and costs money:** one embedding call per sentence and one summary call per table.
- **Local `hi_res` parsing is slow** and needs system packages (poppler, Tesseract).
- **No published evaluation results yet** for the current sample document.