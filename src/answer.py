from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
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


class QuestionType(str, Enum):
    LOCATION = "location"
    TIME = "time"
    COUNT = "count"
    OUTCOME = "outcome"
    GENERIC = "generic"


@dataclass(frozen=True)
class QuestionProfile:
    question: str
    question_lower: str
    question_type: QuestionType
    prefers_named_entities: bool


@dataclass(frozen=True)
class RegexFeature:
    name: str
    pattern: re.Pattern[str]
    weight: float
    use_original_text: bool = False


@dataclass(frozen=True)
class QuestionFeatureMatcher:
    positive_features: tuple[RegexFeature, ...] = ()
    negative_features: tuple[RegexFeature, ...] = ()

    def score(self, sentence: str, sentence_lower: str) -> float:
        bonus = 0.0
        for feature in self.positive_features:
            target = sentence if feature.use_original_text else sentence_lower
            if feature.pattern.search(target):
                bonus += feature.weight
        for feature in self.negative_features:
            target = sentence if feature.use_original_text else sentence_lower
            if feature.pattern.search(target):
                bonus -= feature.weight
        return bonus


PROPER_NOUN_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
DEFINITION_LEAD_PATTERN = re.compile(r"\b(is|was)\s+(an?|the)\b")

QUESTION_TYPE_TRIGGERS: tuple[tuple[QuestionType, tuple[re.Pattern[str], ...]], ...] = (
    (QuestionType.LOCATION, (re.compile(r"\bwhere\b"),)),
    (
        QuestionType.TIME,
        (
            re.compile(r"\bwhen\b"),
            re.compile(r"\bwhat day\b"),
            re.compile(r"\bwhat year\b"),
        ),
    ),
    (
        QuestionType.COUNT,
        (
            re.compile(r"\bhow many\b"),
            re.compile(r"\bhow much\b"),
        ),
    ),
    (
        QuestionType.OUTCOME,
        (
            re.compile(r"\bwon\b"),
            re.compile(r"\bwinner\b"),
        ),
    ),
)

QUESTION_TYPE_MATCHERS: dict[QuestionType, QuestionFeatureMatcher] = {
    QuestionType.LOCATION: QuestionFeatureMatcher(
        positive_features=(
            RegexFeature(
                name="location_preposition",
                pattern=re.compile(r"\b(at|in|near|inside)\b"),
                weight=2.5,
            ),
            RegexFeature(
                name="location_noun",
                pattern=re.compile(r"\b(stadium|city|california|area|bay)\b"),
                weight=1.5,
            ),
            RegexFeature(
                name="location_event_phrase",
                pattern=re.compile(r"\b(played|take place|took place|held at|hosted at)\b"),
                weight=4.0,
            ),
        ),
        negative_features=(
            RegexFeature(
                name="historical_host_reference",
                pattern=re.compile(r"\blast hosted\b"),
                weight=2.0,
            ),
        ),
    ),
    QuestionType.TIME: QuestionFeatureMatcher(
        positive_features=(
            RegexFeature(
                name="month_reference",
                pattern=re.compile(
                    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b"
                ),
                weight=2.5,
            ),
            RegexFeature(
                name="year_reference",
                pattern=re.compile(r"\b\d{4}\b"),
                weight=1.5,
            ),
            RegexFeature(
                name="explicit_date_phrase",
                pattern=re.compile(r"\b(played on|held on|on [a-z]+ \d{1,2}, \d{4})\b"),
                weight=3.0,
            ),
        ),
    ),
    QuestionType.COUNT: QuestionFeatureMatcher(
        positive_features=(
            RegexFeature(
                name="count_token",
                pattern=re.compile(
                    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
                ),
                weight=2.5,
            ),
        ),
    ),
    QuestionType.OUTCOME: QuestionFeatureMatcher(
        positive_features=(
            RegexFeature(
                name="outcome_terms",
                pattern=re.compile(r"\b(won|defeated|champion|title)\b"),
                weight=3.0,
            ),
            RegexFeature(
                name="strong_outcome_phrase",
                pattern=re.compile(r"\bdefeated\b.*\btitle\b|\btitle\b.*\bdefeated\b"),
                weight=2.0,
            ),
        ),
    ),
    QuestionType.GENERIC: QuestionFeatureMatcher(),
}


def _sentence_split(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9']+", text.lower()))


def detect_question_profile(question: str) -> QuestionProfile:
    question_lower = question.lower()
    question_type = QuestionType.GENERIC
    for candidate_type, trigger_patterns in QUESTION_TYPE_TRIGGERS:
        if any(pattern.search(question_lower) for pattern in trigger_patterns):
            question_type = candidate_type
            break

    prefers_named_entities = (
        question_type in {QuestionType.OUTCOME, QuestionType.GENERIC}
        and question_lower.startswith(("who", "which", "what"))
    )
    return QuestionProfile(
        question=question,
        question_lower=question_lower,
        question_type=question_type,
        prefers_named_entities=prefers_named_entities,
    )


def score_question_features(profile: QuestionProfile, sentence: str) -> float:
    sentence_lower = sentence.lower()
    matcher = QUESTION_TYPE_MATCHERS[profile.question_type]
    bonus = matcher.score(sentence, sentence_lower)

    if profile.prefers_named_entities and PROPER_NOUN_PATTERN.search(sentence):
        bonus += 1.0
    if DEFINITION_LEAD_PATTERN.search(sentence_lower):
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

    profile = detect_question_profile(question)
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
            + score_question_features(profile, sentence)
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
