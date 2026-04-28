from __future__ import annotations

from pathlib import Path

import numpy as np

from src.chunk import Chunk


DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


def load_encoder(
    model_name: str = DEFAULT_MODEL_NAME,
    cache_folder: Path | None = None,
    local_files_only: bool = False,
):
    from sentence_transformers import SentenceTransformer

    if cache_folder is not None:
        cache_folder.mkdir(parents=True, exist_ok=True)
    return SentenceTransformer(
        model_name,
        cache_folder=str(cache_folder) if cache_folder is not None else None,
        local_files_only=local_files_only,
    )


def encode_texts(model, texts: list[str]) -> np.ndarray:
    return _encode(model, texts, mode="document")


def _encode(model, texts: list[str], mode: str) -> np.ndarray:
    if mode == "document" and hasattr(model, "encode_document"):
        embeddings = model.encode_document(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    elif mode == "query" and hasattr(model, "encode_query"):
        embeddings = model.encode_query(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    else:
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return np.asarray(embeddings, dtype=float)


def encode_chunks(model, chunks: list[Chunk]) -> np.ndarray:
    return _encode(model, [chunk.text for chunk in chunks], mode="document")


def encode_query(model, query: str) -> np.ndarray:
    return _encode(model, [query], mode="query")[0]


def save_embeddings(embeddings: np.ndarray, embeddings_path: Path) -> None:
    np.save(embeddings_path, embeddings)


def load_embeddings(embeddings_path: Path) -> np.ndarray:
    return np.load(embeddings_path)
