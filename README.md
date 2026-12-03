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