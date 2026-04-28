from __future__ import annotations

from dataclasses import dataclass

from src.ingest import EvaluationExample
from src.retrieve import RetrievedChunk, retrieve_top_k


@dataclass(frozen=True)
class EvaluationSummary:
    total_questions: int
    hits: int
    recall_at_k: float
    hit_examples: list[dict[str, object]]
    miss_examples: list[dict[str, object]]


def evaluate_recall_at_k(
    evaluation_examples: list[EvaluationExample],
    chunks,
    embeddings,
    model,
    top_k: int,
) -> EvaluationSummary:
    hits = 0
    hit_examples: list[dict[str, object]] = []
    miss_examples: list[dict[str, object]] = []

    for example in evaluation_examples:
        results = retrieve_top_k(
            query=example.question,
            chunks=chunks,
            embeddings=embeddings,
            model=model,
            top_k=top_k,
        )
        hit = _has_context_hit(example.context_id, results)
        retrieved_citations = [result.chunk.citation for result in results]
        preview = {
            "question": example.question,
            "expected_context_id": example.context_id,
            "retrieved_citations": retrieved_citations,
            "hit": hit,
        }
        if hit:
            hits += 1
            if len(hit_examples) < 3:
                hit_examples.append(preview)
        elif len(miss_examples) < 3:
            miss_examples.append(preview)

    total_questions = len(evaluation_examples)
    recall_at_k = hits / total_questions if total_questions else 0.0
    return EvaluationSummary(
        total_questions=total_questions,
        hits=hits,
        recall_at_k=recall_at_k,
        hit_examples=hit_examples,
        miss_examples=miss_examples,
    )


def _has_context_hit(context_id: str, results: list[RetrievedChunk]) -> bool:
    return any(context_id in result.chunk.context_ids for result in results)
