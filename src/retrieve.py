from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.chunk import Chunk, load_chunks, save_chunks
from src.embed import encode_query, load_embeddings, save_embeddings


DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.35


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


def retrieve_top_k(
    query: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    model,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievedChunk]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not chunks or embeddings.size == 0:
        return []

    query_embedding = encode_query(model, query).reshape(1, -1)
    scores = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]

    return [
        RetrievedChunk(chunk=chunks[index], score=float(scores[index]))
        for index in top_indices
    ]


def has_sufficient_evidence(
    results: list[RetrievedChunk],
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> bool:
    return bool(results) and results[0].score >= threshold


def save_index(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    config: dict[str, Any],
    chunks_path: Path,
    embeddings_path: Path,
    config_path: Path,
) -> None:
    save_chunks(chunks, chunks_path)
    save_embeddings(embeddings, embeddings_path)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_index(
    chunks_path: Path,
    embeddings_path: Path,
    config_path: Path,
) -> tuple[list[Chunk], np.ndarray, dict[str, Any]]:
    chunks = load_chunks(chunks_path)
    embeddings = load_embeddings(embeddings_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return chunks, embeddings, config
