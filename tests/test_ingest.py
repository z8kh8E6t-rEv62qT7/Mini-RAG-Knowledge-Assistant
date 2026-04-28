from src import ingest


def test_build_documents_groups_titles_and_tracks_context_provenance():
    rows = [
        {
            "id": "q1",
            "title": "RAG",
            "context": "Retrieval augmented generation grounds answers in retrieved documents.",
            "question": "What does RAG ground answers in?",
            "answers": {"text": ["retrieved documents"], "answer_start": [49]},
        },
        {
            "id": "q2",
            "title": "RAG",
            "context": "Retrieval augmented generation grounds answers in retrieved documents.",
            "question": "What does RAG retrieve?",
            "answers": {"text": ["documents"], "answer_start": [59]},
        },
        {
            "id": "q3",
            "title": "Embeddings",
            "context": "Embeddings map text into vectors.",
            "question": "What do embeddings map text into?",
            "answers": {"text": ["vectors"], "answer_start": [25]},
        },
    ]

    documents, examples = ingest.build_documents(rows)

    assert len(documents) == 2
    rag_doc = next(document for document in documents if document.source_title == "RAG")
    assert len(rag_doc.contexts) == 1
    assert rag_doc.contexts[0].row_ids == ["q1", "q2"]
    assert examples[0].context_id == examples[1].context_id
    assert examples[2].context_id != examples[0].context_id
