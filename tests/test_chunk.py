from src import chunk
from src.ingest import AggregatedDocument, ContextSpan


def test_build_chunks_uses_overlap_and_context_tracking():
    context_one_words = [f"alpha{i}" for i in range(10)]
    context_two_words = [f"beta{i}" for i in range(10)]
    document = AggregatedDocument(
        source_title="Doc",
        text=" ".join(context_one_words + context_two_words),
        contexts=[
            ContextSpan(
                context_id="doc::context-0",
                text=" ".join(context_one_words),
                row_ids=["r1"],
                word_start=0,
                word_end=10,
            ),
            ContextSpan(
                context_id="doc::context-1",
                text=" ".join(context_two_words),
                row_ids=["r2"],
                word_start=10,
                word_end=20,
            ),
        ],
    )

    chunks = chunk.build_chunks([document], chunk_size=12, chunk_overlap=4)

    assert [item.start_word for item in chunks] == [0, 8]
    assert chunks[0].context_ids == ["doc::context-0", "doc::context-1"]
    assert chunks[1].context_ids == ["doc::context-0", "doc::context-1"]
