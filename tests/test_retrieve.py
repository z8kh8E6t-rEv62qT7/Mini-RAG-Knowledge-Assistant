import numpy as np

from src.chunk import Chunk
from src import retrieve


class FakeRetrieverModel:
    def encode_query(self, texts, convert_to_numpy=True, show_progress_bar=False):
        mapping = {
            "where does alice live": np.array([1.0, 0.0]),
        }
        return np.vstack([mapping[text.lower()] for text in texts])


def test_retrieve_top_k_orders_chunks_by_similarity():
    chunks = [
        Chunk(
            source_title="Doc A",
            chunk_id=0,
            text="Alice lives in Denver.",
            start_word=0,
            end_word=4,
            context_ids=["a"],
            row_ids=["r1"],
        ),
        Chunk(
            source_title="Doc B",
            chunk_id=0,
            text="Bob lives in Seattle.",
            start_word=0,
            end_word=4,
            context_ids=["b"],
            row_ids=["r2"],
        ),
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])

    results = retrieve.retrieve_top_k(
        query="Where does Alice live",
        chunks=chunks,
        embeddings=embeddings,
        model=FakeRetrieverModel(),
        top_k=2,
    )

    assert [result.chunk.source_title for result in results] == ["Doc A", "Doc B"]
    assert results[0].score > results[1].score
