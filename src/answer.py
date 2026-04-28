from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src import embed
from src.retrieve import DEFAULT_SIMILARITY_THRESHOLD, RetrievedChunk, has_sufficient_evidence


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    citations: list[str]
    abstained: bool


def _sentence_split(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9']+", text.lower()))


def _question_intent_bonus(question: str, sentence: str) -> float:
    question_lower = question.lower()
    sentence_lower = sentence.lower()
    bonus = 0.0

    if "where" in question_lower:
        if re.search(r"\b(at|in|near|inside)\b", sentence_lower):
            bonus += 2.5
        if re.search(r"\b(stadium|city|california|area|bay)\b", sentence_lower):
            bonus += 1.5
        if re.search(r"\b(played|take place|took place|held at|hosted at)\b", sentence_lower):
            bonus += 4.0
        if "last hosted" in sentence_lower:
            bonus -= 2.0

    if "when" in question_lower or "what day" in question_lower or "what year" in question_lower:
        if re.search(
            r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
            sentence_lower,
        ):
            bonus += 2.5
        if re.search(r"\b\d{4}\b", sentence_lower):
            bonus += 1.5
        if re.search(r"\b(played on|held on|on [a-z]+ \d{1,2}, \d{4})\b", sentence_lower):
            bonus += 3.0

    if "how many" in question_lower or "how much" in question_lower:
        if re.search(
            r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b",
            sentence_lower,
        ):
            bonus += 2.5

    if "won" in question_lower or "winner" in question_lower:
        if re.search(r"\b(won|defeated|champion|title)\b", sentence_lower):
            bonus += 3.0
        if "defeated" in sentence_lower and "title" in sentence_lower:
            bonus += 2.0

    if question_lower.startswith(("who", "which", "what")):
        if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", sentence):
            bonus += 1.0

    if re.search(r"\b(is|was)\s+(an?|the)\b", sentence_lower):
        bonus -= 0.75

    return bonus


def build_grounded_answer(
    question: str,
    results: list[RetrievedChunk],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    model=None,
) -> GroundedAnswer:
    citations = [result.chunk.citation for result in results]
    if not has_sufficient_evidence(results, threshold=threshold):
        return GroundedAnswer(
            answer=(
                "I cannot answer confidently from the retrieved material because "
                "the available evidence is too weak or not specific enough."
            ),
            citations=citations,
            abstained=True,
        )

    query_tokens = _token_set(question)
    query_embedding = None
    candidate_sentences: list[tuple[float, str, str]] = []
    seen_sentences: set[str] = set()
    sentence_bank: list[tuple[str, str, float, int]] = []

    for result in results:
        for sentence in _sentence_split(result.chunk.text):
            normalized = sentence.lower()
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)
            sentence_tokens = _token_set(sentence)
            lexical_overlap = len(query_tokens & sentence_tokens)
            if lexical_overlap == 0 and result.score < threshold + 0.05:
                continue
            sentence_bank.append(
                (
                    sentence,
                    result.chunk.citation,
                    result.score,
                    lexical_overlap,
                )
            )

    if model is not None and sentence_bank:
        query_embedding = embed.encode_query(model, question).reshape(1, -1)
        sentence_embeddings = embed.encode_texts(
            model,
            [sentence for sentence, _, _, _ in sentence_bank],
        )
        semantic_scores = cosine_similarity(query_embedding, sentence_embeddings)[0]
    else:
        semantic_scores = np.zeros(len(sentence_bank), dtype=float)

    for index, (sentence, citation, retrieval_score, lexical_overlap) in enumerate(sentence_bank):
        length_penalty = min(len(sentence.split()) / 40, 1.0)
        score = (
            float(semantic_scores[index]) * 6
            + lexical_overlap * 1.5
            + retrieval_score * 3
            + _question_intent_bonus(question, sentence)
            - length_penalty
        )
        candidate_sentences.append((score, sentence, citation))

    candidate_sentences.sort(key=lambda item: item[0], reverse=True)
    selected_sentences: list[str] = []
    selected_citations: list[str] = []

    top_score = candidate_sentences[0][0]
    for score, sentence, citation in candidate_sentences:
        if selected_sentences and score < top_score * 0.72:
            continue
        if citation not in selected_citations:
            selected_citations.append(citation)
        selected_sentences.append(sentence)
        if len(selected_sentences) == 2:
            break

    if not selected_sentences:
        return GroundedAnswer(
            answer=(
                "I found related passages, but none were specific enough to extract "
                "a grounded answer without overreaching."
            ),
            citations=citations,
            abstained=True,
        )

    if len(selected_sentences) == 1 and len(results) > 1:
        fallback_sentence = (
            f"The strongest supporting passage appears in {results[0].chunk.citation}."
        )
        selected_sentences.append(fallback_sentence)

    answer = " ".join(selected_sentences[:2])
    return GroundedAnswer(
        answer=answer,
        citations=selected_citations,
        abstained=False,
    )
