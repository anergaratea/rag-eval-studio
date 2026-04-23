from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_eval_studio.pipeline import answer_overlap, retrieval_hit


def test_answer_overlap_detects_shared_terms():
    score = answer_overlap("the system tracks quality metrics", "quality metrics")
    assert score == 1.0


def test_retrieval_hit_detects_expected_document():
    contexts = [{"doc_id": "kpi_monitoring"}, {"doc_id": "benchmarking"}]
    assert retrieval_hit(contexts, "benchmarking") == 1
