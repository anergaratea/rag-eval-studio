from pathlib import Path
import sys

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_eval_studio.pipeline import (
    answer_question,
    benchmark_configs,
    load_eval_set,
    load_knowledge_base,
)


DOCS_DIR = ROOT / "data" / "sample_docs"
EVAL_SET_PATH = ROOT / "data" / "eval_set.json"

KNOWLEDGE_BASE = load_knowledge_base(DOCS_DIR)
EVAL_SET = load_eval_set(EVAL_SET_PATH)


def interactive_qa(question: str, chunk_size: int, top_k: int):
    result = answer_question(question, KNOWLEDGE_BASE, chunk_size=chunk_size, top_k=top_k)
    contexts = pd.DataFrame(result["contexts"])
    return result["answer"], contexts


def run_benchmark(chunk_sizes: str, top_ks: str):
    parsed_chunk_sizes = [int(value.strip()) for value in chunk_sizes.split(",") if value.strip()]
    parsed_top_ks = [int(value.strip()) for value in top_ks.split(",") if value.strip()]
    results = benchmark_configs(KNOWLEDGE_BASE, EVAL_SET, parsed_chunk_sizes, parsed_top_ks)
    return pd.DataFrame(results).sort_values(
        by=["retrieval_hit_rate", "answer_overlap", "avg_context_relevance"],
        ascending=False,
    )


with gr.Blocks(title="RAG Eval Studio") as demo:
    gr.Markdown(
        """
        # RAG Eval Studio
        Benchmark retrieval and answer quality for a small RAG pipeline.
        """
    )

    with gr.Tab("Interactive QA"):
        question = gr.Textbox(
            label="Question",
            value="How does the KPI pipeline help with client follow-up?",
            lines=2,
        )
        chunk_size = gr.Slider(120, 420, value=220, step=20, label="Chunk Size")
        top_k = gr.Slider(1, 5, value=3, step=1, label="Top K")
        run_button = gr.Button("Run QA", variant="primary")
        answer_output = gr.Textbox(label="Generated Answer", lines=6)
        contexts_output = gr.Dataframe(label="Retrieved Contexts")
        run_button.click(interactive_qa, [question, chunk_size, top_k], [answer_output, contexts_output])

    with gr.Tab("Experiment Lab"):
        chunk_sizes = gr.Textbox(label="Chunk sizes", value="140,220,320")
        top_ks = gr.Textbox(label="Top K values", value="2,3,4")
        benchmark_button = gr.Button("Run Benchmark", variant="primary")
        benchmark_output = gr.Dataframe(label="Results")
        benchmark_button.click(run_benchmark, [chunk_sizes, top_ks], [benchmark_output])


if __name__ == "__main__":
    demo.launch()
