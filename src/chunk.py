from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

from src.ingest import AggregatedDocument


DEFAULT_CHUNK_SIZE = 220
DEFAULT_CHUNK_OVERLAP = 40


@dataclass(frozen=True)
class Chunk:
    source_title: str
    chunk_id: int
    text: str
    start_word: int
    end_word: int
    context_ids: list[str]
    row_ids: list[str]

    @property
    def citation(self) -> str:
        return f"{self.source_title} | chunk {self.chunk_id}"


def build_chunks(
    documents: Iterable[AggregatedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")

    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []

    for document in documents:
        words = document.text.split()
        if not words:
            continue

        chunk_id = 0
        for start in range(0, len(words), step):
            end = min(start + chunk_size, len(words))
            chunk_words = words[start:end]
            if not chunk_words:
                continue

            overlapping_context_ids: list[str] = []
            overlapping_row_ids: list[str] = []
            for context in document.contexts:
                overlaps = context.word_start < end and context.word_end > start
                if overlaps:
                    overlapping_context_ids.append(context.context_id)
                    for row_id in context.row_ids:
                        if row_id not in overlapping_row_ids:
                            overlapping_row_ids.append(row_id)

            chunks.append(
                Chunk(
                    source_title=document.source_title,
                    chunk_id=chunk_id,
                    text=" ".join(chunk_words),
                    start_word=start,
                    end_word=end,
                    context_ids=overlapping_context_ids,
                    row_ids=overlapping_row_ids,
                )
            )
            chunk_id += 1

            if end == len(words):
                break

    return chunks


def save_chunks(chunks: list[Chunk], chunks_path: Path) -> None:
    chunks_path.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], indent=2),
        encoding="utf-8",
    )


def load_chunks(chunks_path: Path) -> list[Chunk]:
    payload = json.loads(chunks_path.read_text(encoding="utf-8"))
    return [
        Chunk(
            source_title=item["source_title"],
            chunk_id=item["chunk_id"],
            text=item["text"],
            start_word=item["start_word"],
            end_word=item["end_word"],
            context_ids=list(item["context_ids"]),
            row_ids=list(item["row_ids"]),
        )
        for item in payload
    ]
