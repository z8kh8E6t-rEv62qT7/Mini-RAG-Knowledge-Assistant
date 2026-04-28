import numpy as np

from src import main


class FakeSentenceTransformer:
    def encode_document(self, texts, convert_to_numpy=True, show_progress_bar=False):
        return np.vstack([self._vectorize(text) for text in texts])

    def encode_query(self, texts, convert_to_numpy=True, show_progress_bar=False):
        return np.vstack([self._vectorize(text) for text in texts])

    def _vectorize(self, text: str):
        lowered = text.lower()
        if "alice" in lowered and "denver" in lowered:
            return np.array([1.0, 0.0, 0.0])
        if "bob" in lowered and "seattle" in lowered:
            return np.array([0.0, 1.0, 0.0])
        if "where does alice live" in lowered:
            return np.array([1.0, 0.0, 0.0])
        return np.array([0.0, 0.0, 1.0])


def test_cli_smoke_flow_builds_and_answers(monkeypatch, tmp_path, capsys):
    rows = [
        {
            "id": "q1",
            "title": "People",
            "context": "Alice lives in Denver and works on retrieval systems.",
            "question": "Where does Alice live?",
            "answers": {"text": ["Denver"], "answer_start": [15]},
        },
        {
            "id": "q2",
            "title": "People",
            "context": "Bob lives in Seattle and builds evaluation dashboards.",
            "question": "Where does Bob live?",
            "answers": {"text": ["Seattle"], "answer_start": [13]},
        },
    ]

    monkeypatch.setattr(main.ingest, "load_squad_subset", lambda **_: rows)
    monkeypatch.setattr(main.embed, "load_encoder", lambda *args, **kwargs: FakeSentenceTransformer())

    exit_code = main.run_cli(
        ["--build-index", "--question", "Where does Alice live?"],
        artifacts_dir=tmp_path / "artifacts",
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Index build completed." in output
    assert "Question: Where does Alice live?" in output
    assert "Alice lives in Denver" in output
    assert "Citations: People | chunk 0" in output
