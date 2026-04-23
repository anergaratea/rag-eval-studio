# RAG Eval Studio

`RAG Eval Studio` is a lightweight open-source playground to benchmark retrieval-augmented generation pipelines without depending on paid APIs.

It is designed as a portfolio project for showcasing:

- document ingestion and chunking strategies
- retrieval quality analysis
- answer generation with an offline-friendly baseline
- KPI tracking for RAG experiments
- comparison of different pipeline configurations

## Why this project exists

RAG systems are difficult to improve if you do not measure them properly. This repo turns that idea into a compact, recruiter-friendly project: ingest a knowledge base, run retrieval, generate answers, and compare experiment settings with transparent metrics.

The project is inspired by the current open-source ecosystem around RAG evaluation and Hugging Face's public learning materials on benchmarking RAG systems.

## Features

- Load a knowledge base from Markdown files
- Create chunked retrieval indexes with configurable chunk sizes
- Retrieve supporting passages with TF-IDF cosine similarity
- Generate grounded answers using an extractive baseline
- Evaluate answer overlap and retrieval hit-rate
- Compare multiple configurations in one run
- Explore everything through a Gradio interface

## Repository structure

```text
rag-eval-studio/
├── app.py
├── requirements.txt
├── data/
│   ├── eval_set.json
│   └── sample_docs/
├── src/
│   └── rag_eval_studio/
└── tests/
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open the local Gradio URL shown in the terminal.

## Example workflow

1. Load the sample knowledge base from `data/sample_docs/`.
2. Ask a question in the `Interactive QA` tab.
3. Run the benchmark in the `Experiment Lab` tab.
4. Compare metrics such as:
   - `answer_overlap`
   - `retrieval_hit_rate`
   - `avg_context_relevance`

## Example KPIs

- `answer_overlap`: token-level overlap between predicted and expected answer
- `retrieval_hit_rate`: whether the retrieved context contains the expected evidence
- `avg_context_relevance`: mean similarity score of retrieved chunks

## Tech stack

- Python
- pandas
- scikit-learn
- Gradio

## Portfolio angle

This repo is useful to demonstrate:

- practical understanding of RAG quality measurement
- experimentation mindset
- KPI-oriented AI engineering
- ability to turn AI concepts into shareable tooling

## Roadmap

- Add optional embedding-based retrieval with sentence-transformers
- Add LLM-based judging for richer evaluations
- Export experiment runs to CSV or Parquet
- Add FastAPI endpoints for remote execution

## License

MIT
