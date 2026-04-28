# Mini RAG Knowledge Assistant

This project implements a small retrieval-augmented generation (RAG) prototype for local question answering over a deterministic subset of Hugging Face `rajpurkar/squad`. The system ingests source rows, groups them into document-level sources by title, chunks the aggregated text, computes embeddings, retrieves the most relevant evidence for a user query, and produces a citation-grounded extractive answer or an explicit evidence-insufficient response.

The goal is to keep the project small enough to finish in a day while still covering the core RAG workflow end to end:

- dataset ingestion
- chunking with provenance
- embedding generation
- top-k cosine retrieval
- grounded answer construction
- simple Recall@3 evaluation

## Project Layout

```text
.
├── README.md
├── requirements.txt
├── reports/
│   └── example_outputs.md
├── src/
│   ├── __init__.py
│   ├── answer.py
│   ├── chunk.py
│   ├── embed.py
│   ├── evaluate.py
│   ├── ingest.py
│   ├── main.py
│   └── retrieve.py
└── tests/
    ├── conftest.py
    ├── test_answer.py
    ├── test_chunk.py
    ├── test_ingest.py
    ├── test_main.py
    └── test_retrieve.py
```

Runtime artifacts are written to `artifacts/` and ignored by git.

## Default Configuration

- Dataset: `rajpurkar/squad`
- Split: `validation`
- Row limit: first `1000` rows
- Chunk size: `220` words
- Chunk overlap: `40` words
- Embedding model: `all-MiniLM-L6-v2`
- Retrieval: cosine similarity, `top_k=3`
- Minimum similarity threshold: `0.35`
- Answer style: extractive short answer without any external LLM

## Setup

Create a local virtual environment and install the dependencies:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

Build the local dataset snapshot, chunk metadata, and cached embeddings:

```bash
.venv/bin/python -m src.main --build-index
```

Ask a one-shot question:

```bash
.venv/bin/python -m src.main --question "Which NFL team won Super Bowl 50?"
```

Start the interactive loop:

```bash
.venv/bin/python -m src.main --interactive
```

Run Recall@3 evaluation over the ingested subset:

```bash
.venv/bin/python -m src.main --evaluate
```

## What Gets Cached

The app stores all runtime data under `artifacts/`:

- `hf_cache/`: Hugging Face dataset cache
- `model_cache/`: local Sentence Transformers cache
- `documents.json`: aggregated title-level documents with context provenance
- `evaluation_examples.json`: question set derived from the ingested SQuAD rows
- `chunks.json`: chunk metadata with overlapping context ids and row ids
- `embeddings.npy`: cached chunk embeddings
- `index_config.json`: build configuration and summary counts

After the index is built, retrieval and evaluation run against these local artifacts.

## Evaluation

On the current default configuration, the built-in evaluation reports:

```text
Total questions: 1000
Hits@3: 816
Recall@3: 0.8160
```

The evaluation checks whether at least one of the retrieved top-3 chunks overlaps the original supporting SQuAD context for a question.

## Testing

Run the automated test suite with:

```bash
.venv/bin/pytest
```

The tests cover:

- title aggregation and provenance tracking
- chunk sizing and overlap behavior
- retrieval ordering
- threshold-based abstention
- answer citation behavior
- one smoke flow through the CLI with a controlled fixture dataset

## Known Limitations

- The default subset is intentionally deterministic, but because SQuAD validation rows are ordered by title, the first 1000 rows produce a narrow corpus.
- The answer generator is extractive and heuristic. It is grounded, but it is not as fluent or precise as an LLM-backed answer stage.
- Retrieval uses cosine similarity over dense embeddings only. There is no reranker in v1.
- The system is CLI-only in this prototype.

## Good Next Steps

- Sample rows across more titles while keeping determinism.
- Add an optional reranker or cross-encoder stage.
- Add an optional LLM answer step that is strictly constrained to retrieved evidence.
- Expand evaluation beyond Recall@3 with answer-support checks and failure-case tagging.
