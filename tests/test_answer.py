from src import answer
from src.chunk import Chunk
from src.retrieve import RetrievedChunk


def test_detect_question_profile_classifies_location_questions():
    profile = answer.detect_question_profile("Where did Super Bowl 50 take place?")

    assert profile.question_type is answer.QuestionType.LOCATION
    assert profile.prefers_named_entities is False


def test_score_question_features_prefers_location_style_sentences():
    profile = answer.detect_question_profile("Where did Super Bowl 50 take place?")

    direct_answer_score = answer.score_question_features(
        profile,
        "The game was played on February 7, 2016, at Levi's Stadium in Santa Clara, California.",
    )
    background_score = answer.score_question_features(
        profile,
        "Super Bowl 50 was an American football game to determine the NFL champion.",
    )

    assert direct_answer_score > background_score


def test_build_grounded_answer_abstains_when_scores_are_low():
    results = [
        RetrievedChunk(
            chunk=Chunk(
                source_title="Doc",
                chunk_id=0,
                text="This text is unrelated.",
                start_word=0,
                end_word=4,
                context_ids=["c1"],
                row_ids=["r1"],
            ),
            score=0.10,
        )
    ]

    grounded = answer.build_grounded_answer("What is RAG?", results, threshold=0.35)

    assert grounded.abstained is True
    assert "cannot answer confidently" in grounded.answer


def test_build_grounded_answer_returns_extract_with_citations():
    results = [
        RetrievedChunk(
            chunk=Chunk(
                source_title="Doc",
                chunk_id=0,
                text=(
                    "Alice lives in Denver. She works on retrieval systems. "
                    "Her team evaluates grounded answers."
                ),
                start_word=0,
                end_word=13,
                context_ids=["c1"],
                row_ids=["r1"],
            ),
            score=0.92,
        )
    ]

    grounded = answer.build_grounded_answer("Where does Alice live?", results, threshold=0.35)

    assert grounded.abstained is False
    assert "Alice lives in Denver." in grounded.answer
    assert grounded.citations == ["Doc | chunk 0"]
