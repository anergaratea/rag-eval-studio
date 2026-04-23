from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


WORD_RE = re.compile(r"\w+")


@dataclass
class Chunk:
    doc_id: str
    text: str


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def load_knowledge_base(folder: Path) -> list[dict]:
    docs = []
    for path in sorted(folder.glob("*.md")):
        docs.append({"doc_id": path.stem, "text": path.read_text(encoding="utf-8")})
    return docs


def load_eval_set(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def chunk_text(text: str, chunk_size: int) -> list[str]:
    words = tokenize(text)
    chunks = []
    for start in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[start : start + chunk_size]))
    return chunks


def build_chunks(knowledge_base: Iterable[dict], chunk_size: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in knowledge_base:
        for chunk in chunk_text(doc["text"], chunk_size):
            chunks.append(Chunk(doc_id=doc["doc_id"], text=chunk))
    return chunks


def retrieve(question: str, knowledge_base: list[dict], chunk_size: int, top_k: int) -> list[dict]:
    chunks = build_chunks(knowledge_base, chunk_size)
    texts = [chunk.text for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [question])
    question_vector = matrix[-1]
    doc_vectors = matrix[:-1]
    similarities = cosine_similarity(question_vector, doc_vectors).flatten()
    ranked = sorted(
        zip(chunks, similarities, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    return [
        {"doc_id": chunk.doc_id, "text": chunk.text, "score": round(float(score), 4)}
        for chunk, score in ranked
    ]


def extractive_answer(question: str, contexts: list[dict]) -> str:
    question_terms = set(tokenize(question))
    best_sentence = ""
    best_score = -math.inf
    for context in contexts:
        sentences = re.split(r"[.!?]\s+", context["text"])
        for sentence in sentences:
            overlap = len(question_terms.intersection(tokenize(sentence)))
            score = overlap + context["score"]
            if score > best_score:
                best_score = score
                best_sentence = sentence
    return best_sentence.strip().capitalize() if best_sentence else "No grounded answer found."


def answer_question(question: str, knowledge_base: list[dict], chunk_size: int, top_k: int) -> dict:
    contexts = retrieve(question, knowledge_base, chunk_size=chunk_size, top_k=top_k)
    return {"answer": extractive_answer(question, contexts), "contexts": contexts}


def answer_overlap(predicted: str, expected: str) -> float:
    predicted_tokens = set(tokenize(predicted))
    expected_tokens = set(tokenize(expected))
    if not expected_tokens:
        return 0.0
    return round(len(predicted_tokens & expected_tokens) / len(expected_tokens), 4)


def retrieval_hit(contexts: list[dict], evidence_doc: str) -> int:
    return int(any(context["doc_id"] == evidence_doc for context in contexts))


def benchmark_configs(
    knowledge_base: list[dict],
    eval_set: list[dict],
    chunk_sizes: list[int],
    top_ks: list[int],
) -> list[dict]:
    results = []
    for chunk_size in chunk_sizes:
        for top_k in top_ks:
            overlaps = []
            hits = []
            relevances = []
            for sample in eval_set:
                result = answer_question(sample["question"], knowledge_base, chunk_size, top_k)
                contexts = result["contexts"]
                overlaps.append(answer_overlap(result["answer"], sample["expected_answer"]))
                hits.append(retrieval_hit(contexts, sample["evidence_doc"]))
                relevances.append(sum(context["score"] for context in contexts) / max(len(contexts), 1))
            results.append(
                {
                    "chunk_size": chunk_size,
                    "top_k": top_k,
                    "answer_overlap": round(sum(overlaps) / len(overlaps), 4),
                    "retrieval_hit_rate": round(sum(hits) / len(hits), 4),
                    "avg_context_relevance": round(sum(relevances) / len(relevances), 4),
                }
            )
    return results
